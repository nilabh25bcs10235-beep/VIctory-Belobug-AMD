//! Command allocators and command lists.
//!
//! The title's inlined code writes packets into a list only while its put
//! pointer is below a limit, and calls the list's method otherwise. Our
//! lists keep the pointer and every limit at zero, so every command reaches
//! the table as a call.
//!
//! Each list records onto a host command list as its methods are called
//! (decision 0007); draw state lives in `crate::draw`. Methods not
//! written yet log once with their caller, so a run lists what to do next.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

#[cfg(windows)]
use std::sync::Arc;
use std::mem::offset_of;

use crate::object::{
    self, ALLOCATOR, E_INVALIDARG, HRESULT, Iid, LIST, Object, S_OK, Table, This, guid,
};
use crate::queue::Written;
use crate::resource::PAGEABLE_IIDS;

const ALLOCATOR_IIDS: [Iid; 4] = [
    guid(
        0x6102dee4,
        0xaf59,
        0x4b09,
        [0xb9, 0x99, 0xb4, 0x4d, 0x73, 0xf0, 0x9b, 0x24],
    ),
    PAGEABLE_IIDS[0],
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];

/// The list interfaces up to `ID3D12GraphicsCommandList6` (the table has
/// all their slots): those whose ids are the same as on PC, the console's
/// own List5 and List6 (Grand Theft Auto VI asks for List6), then the
/// device child's.
const LIST_IIDS: [Iid; 10] = [
    guid(
        0x7116d91c,
        0xe7e4,
        0x47ce,
        [0xb8, 0xc6, 0xec, 0x81, 0x68, 0xf4, 0x37, 0xe5],
    ),
    guid(
        0x5b160d0f,
        0xac1b,
        0x4185,
        [0x8b, 0xa8, 0xb3, 0xae, 0x42, 0xa5, 0xa4, 0x55],
    ),
    guid(
        0x553103fb,
        0x1fe7,
        0x4557,
        [0xbb, 0x38, 0x94, 0x6d, 0x7d, 0x0e, 0x7c, 0xa7],
    ),
    guid(
        0x38c3e585,
        0xff17,
        0x412c,
        [0x91, 0x50, 0x4f, 0xc6, 0xf9, 0xd7, 0x2a, 0x28],
    ),
    guid(
        0x6fda83a7,
        0xb84c,
        0x4e38,
        [0x9a, 0xc8, 0xc7, 0xbd, 0x22, 0x01, 0x6b, 0x3d],
    ),
    guid(
        0x8754318e,
        0xd3a9,
        0x4541,
        [0x98, 0xcf, 0x64, 0x5b, 0x50, 0xdc, 0x48, 0x74],
    ),
    guid(
        0x55050859,
        0x4024,
        0x474c,
        [0x98, 0xcf, 0x64, 0x5b, 0x51, 0xdc, 0x48, 0x74],
    ),
    guid(
        0xc3827890,
        0x4024,
        0x474c,
        [0x98, 0xcf, 0x64, 0x5b, 0x51, 0xdc, 0x48, 0x74],
    ),
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];

#[repr(C)]
struct Allocator {
    object: Object,
    kind: u32,
}

/// The layout the title's inlined code reads.
#[repr(C)]
struct List {
    object: Object,
    kind: u32,
    /// The put pointer, then the plain, draw, API and unbiased API limits:
    /// all zero, so every inline check fails.
    put: [u64; 5],
    reserved: [u32; 64],
    /// State the inline code keeps for building packets; unused by us.
    graphics_root_headers: [u32; 128],
    compute_root_headers: [u32; 128],
    pipeline_shadow: [u32; 8],
    /// Newer titles' lists are larger: Grand Theft Auto VI's state flush
    /// (title+0x32786) copies a pipeline's 32 bytes to +0x544..+0x564 and
    /// tests +0x548, so its layout runs past 0x560. Its size is unknown;
    /// this keeps our fields clear of whatever the title writes there.
    newer: [u32; 256],
    /// Ours, after the console layout: memory handed out by
    /// [`allocate_upload`], kept until the list is reset; the host list the
    /// calls record into (decision 0007), and the draw state the title set.
    uploads: std::sync::Mutex<Vec<Vec<u8>>>,
    /// Replaced at a reset while a submission of it is still to run; titles
    /// use a list on one thread at a time.
    #[cfg(windows)]
    host: std::cell::UnsafeCell<Option<Arc<crate::host::HostList>>>,
    /// The recording before its last wait that followed work, cut there so
    /// that work runs first.
    #[cfg(windows)]
    parts: std::cell::UnsafeCell<Vec<Arc<crate::host::HostList>>>,
    #[cfg(windows)]
    state: std::sync::Mutex<crate::draw::State>,
}
const _: () = assert!(offset_of!(List, put) == 0x18);
const _: () = assert!(offset_of!(List, pipeline_shadow) + 32 == 0x560);

/// Runs `f` with the host list and draw state of a title list, if there
/// is a host GPU.
#[cfg(windows)]
fn with_state(this: This, f: impl FnOnce(&crate::host::HostList, &mut crate::draw::State)) {
    let Some(list) = host_list(this) else { return };
    // SAFETY: the title passes one of our lists.
    let state = unsafe { &(*this.cast::<List>()).state };
    f(list, &mut state.lock().unwrap_or_else(|e| e.into_inner()));
}

/// The host list behind a title list, if there is a host GPU.
#[cfg(windows)]
pub(crate) fn host_list<'a>(this: This) -> Option<&'a crate::host::HostList> {
    if this.is_null() {
        return None;
    }
    // SAFETY: the title passes one of our lists.
    unsafe { (*(*this.cast::<List>()).host.get()).as_deref() }
}

/// A title list's recording, submitted.
#[cfg(windows)]
pub(crate) struct Submitted(Arc<crate::host::HostList>);

// SAFETY: host lists are free-threaded objects, recorded by one thread and,
// once closed, run by one.
#[cfg(windows)]
unsafe impl Send for Submitted {}

#[cfg(windows)]
impl Submitted {
    /// The host list itself, to keep past the submission's return.
    pub(crate) fn shared(&self) -> Arc<crate::host::HostList> {
        self.0.clone()
    }
}

#[cfg(windows)]
impl std::ops::Deref for Submitted {
    type Target = crate::host::HostList;
    fn deref(&self) -> &crate::host::HostList {
        &self.0
    }
}

/// What a submission of a title list runs, however the title goes on to use
/// the list.
#[cfg(windows)]
pub(crate) fn submitted(this: This) -> Vec<Submitted> {
    if this.is_null() {
        return Vec::new();
    }
    // SAFETY: the title passes one of our lists, closed.
    let (parts, host) = unsafe {
        let list = &*this.cast::<List>();
        (&*list.parts.get(), &*list.host.get())
    };
    parts.iter().chain(host).cloned().map(Submitted).collect()
}

/// Cuts a list's recording before a wait, if work precedes it: the rest goes
/// into another host list, with the state the title set.
#[cfg(windows)]
fn cut(this: This) {
    if !host_list(this).is_some_and(|l| l.worked()) {
        return;
    }
    let Some(next) = spare() else { return };
    // SAFETY: one of our lists; the title uses it on one thread at a time,
    // and no reference to the host list is in use here.
    let (host, parts, state) = unsafe {
        let list = &*this.cast::<List>();
        (&mut *list.host.get(), &mut *list.parts.get(), &list.state)
    };
    let mut state = state.lock().unwrap_or_else(|e| e.into_inner());
    state.end_hoist();
    if let Some(old) = host.replace(next) {
        old.close();
        parts.push(old);
    }
    if let Some(next) = host {
        state.continue_in(next);
    }
}

/// Before an indirect draw (`crate::indirect::hoisting`): unless the clamps
/// of the list's draws already go to a list before it and nothing since may
/// have written arguments, the recording is cut here; a list for the clamps
/// of the draws to come follows what was recorded, and the recording goes
/// on in another list after it, with the state the title set.
#[cfg(windows)]
fn hoist(this: This) {
    if !crate::indirect::hoisting() {
        return;
    }
    // SAFETY: one of our lists; the title uses it on one thread at a time,
    // and no reference to the host list is in use here.
    let (host, parts, state) = unsafe {
        let list = &*this.cast::<List>();
        (&mut *list.host.get(), &mut *list.parts.get(), &list.state)
    };
    let mut state = state.lock().unwrap_or_else(|e| e.into_inner());
    let Some(current) = host.as_ref() else { return };
    if state.hoists_into(current) {
        return;
    }
    state.end_hoist();
    // A query that runs ends with the list it began in: its draws stay in
    // one list, their clamps before each (modes 5 and 6 cut all the same,
    // to find faults).
    if current.open_queries() > 0 {
        crate::indirect::CUTS[1].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        if crate::indirect::hoist_mode() < 5 {
            return;
        }
    }
    crate::indirect::CUTS[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let Some(next) = spare() else { return };
    // What was recorded keeps its place; with no work in it, it holds the
    // clamps itself (the state set in it does them no harm).
    let clamps = if current.worked() || crate::indirect::hoist_mode() == 5 {
        let Some(clamps) = spare() else { return };
        if let Some(old) = host.replace(next) {
            old.close();
            parts.push(old);
        }
        clamps
    } else {
        let Some(old) = host.replace(next) else { return };
        old
    };
    parts.push(clamps.clone());
    if let Some(next) = host {
        state.continue_in(next);
        state.hoist(clamps, next);
    }
}

/// Host lists the title's lists were parted from while a submission of them
/// was still to run, reused once it has.
#[cfg(windows)]
static PARTED: std::sync::Mutex<Vec<Submitted>> = std::sync::Mutex::new(Vec::new());

/// A host list to record into, open: one that has run, or a new one.
#[cfg(windows)]
fn spare() -> Option<Arc<crate::host::HostList>> {
    let mut parted = PARTED.lock().unwrap_or_else(|e| e.into_inner());
    let spare = parted
        .iter()
        .position(|l| Arc::strong_count(&l.0) == 1)
        .map(|i| parted.swap_remove(i).0);
    drop(parted);
    if let Some(list) = spare {
        list.release_kept();
        list.reset();
        return Some(list);
    }
    let made = crate::host::host()?.new_list();
    match made {
        #[allow(clippy::arc_with_non_send_sync)] // see `Submitted`
        Ok(list) => Some(Arc::new(list)),
        Err(error) => {
            tracing::warn!(%error, "no host command list");
            None
        }
    }
}

#[cfg(windows)]
impl Drop for List {
    fn drop(&mut self) {
        // What a submission still to run needs of the list.
        if let Some(host) = self.host.get_mut()
            && Arc::strong_count(host) > 1
        {
            host.keep_until_run(Box::new((
                std::mem::take(&mut self.uploads),
                std::mem::take(&mut self.state),
            )));
        }
    }
}

pub(crate) extern "system" fn create_allocator(
    _: This,
    kind: u32,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    let allocator = Box::new(Allocator {
        object: Object::new(&ALLOCATOR_FUNCTIONS),
        kind,
    });
    object::hand_out(ALLOCATOR, allocator, iid, &ALLOCATOR_IIDS, out)
}

/// Lists start open, as in D3D12.
pub(crate) extern "system" fn create_list(
    _: This,
    _nodes: u32,
    kind: u32,
    allocator: This,
    _pipeline: This,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    new_list(kind, allocator, iid, out)
}

/// The console's list creation: type, flags, node mask and barrier batch
/// size in a description.
#[repr(C)]
#[derive(Debug)]
pub(crate) struct ListDesc {
    kind: u32,
    flags: u32,
    nodes: u32,
    barrier_batch: u32,
}

pub(crate) extern "system" fn create_list_x(
    _: This,
    desc: *const ListDesc,
    allocator: This,
    _pipeline: This,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    tracing::debug!(?desc, "console command list");
    new_list(desc.kind, allocator, iid, out)
}

fn new_list(kind: u32, allocator: This, iid: *const Iid, out: *mut This) -> HRESULT {
    if allocator.is_null() {
        return E_INVALIDARG;
    }
    tracing::debug!(kind, "command list");
    let list = Box::new(List {
        object: if crate::device::newer() {
            Object::new(&NEWER_LIST_FUNCTIONS)
        } else {
            Object::new(&LIST_FUNCTIONS)
        },
        kind,
        put: [0; 5],
        reserved: [0; 64],
        graphics_root_headers: [0; 128],
        compute_root_headers: [0; 128],
        pipeline_shadow: [0; 8],
        newer: [0; 256],
        uploads: Default::default(),
        #[cfg(windows)]
        #[allow(clippy::arc_with_non_send_sync)] // see `Submitted`
        host: crate::host::host()
            .and_then(|h| match h.new_list() {
                Ok(list) => Some(Arc::new(list)),
                Err(e) => {
                    tracing::warn!(error = %e, "no host command list");
                    None
                }
            })
            .into(),
        #[cfg(windows)]
        parts: Default::default(),
        #[cfg(windows)]
        state: Default::default(),
    });
    object::hand_out(LIST, list, iid, &LIST_IIDS, out)
}

extern "system" fn allocator_query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    let found = object::is(iid, &ALLOCATOR_IIDS).then_some(this);
    object::answer(ALLOCATOR, iid, found, out)
}
extern "system" fn allocator_release(this: This) -> u32 {
    object::release_boxed::<Allocator>(this)
}
/// Nothing is recorded, so there is nothing to free.
extern "system" fn allocator_reset(_: This) -> HRESULT {
    S_OK
}

extern "system" fn list_query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    object::answer(LIST, iid, object::is(iid, &LIST_IIDS).then_some(this), out)
}
extern "system" fn list_release(this: This) -> u32 {
    object::release_boxed::<List>(this)
}
extern "system" fn list_type(this: This) -> u32 {
    // SAFETY: `this` is one of our lists.
    unsafe { (*this.cast::<List>()).kind }
}
extern "system" fn close(this: This) -> HRESULT {
    #[cfg(windows)]
    if let Some(host) = host_list(this) {
        // SAFETY: the title passes one of our lists.
        let state = unsafe { &(*this.cast::<List>()).state };
        state.lock().unwrap_or_else(|e| e.into_inner()).end_hoist();
        host.close();
    }
    S_OK
}
extern "system" fn reset(this: This, allocator: This, pipeline: This) -> HRESULT {
    if allocator.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: the title passes one of our lists.
    let uploads = unsafe { &(*this.cast::<List>()).uploads };
    let mut uploads = uploads.lock().unwrap_or_else(|e| e.into_inner());
    #[cfg(windows)]
    {
        // SAFETY: as above; the title uses a list on one thread at a time.
        let (host, state) = unsafe {
            let list = &*this.cast::<List>();
            (&mut *list.host.get(), &list.state)
        };
        let mut state = state.lock().unwrap_or_else(|e| e.into_inner());
        state.end_hoist();
        // SAFETY: as above.
        let parts = unsafe { &mut *(*this.cast::<List>()).parts.get() };
        {
            let mut parted = PARTED.lock().unwrap_or_else(|e| e.into_inner());
            parted.extend(parts.drain(..).map(Submitted));
        }
        if let Some(old) = host.take_if(|h| Arc::strong_count(h) > 1) {
            // A submission of it is still to run, with the memory and the
            // descriptors it was recorded with.
            old.keep_until_run(Box::new((std::mem::take(&mut *uploads), std::mem::take(&mut *state))));
            PARTED.lock().unwrap_or_else(|e| e.into_inner()).push(Submitted(old));
            *host = spare();
            if host.is_none() {
                return crate::object::E_OUTOFMEMORY;
            }
        } else if let Some(host) = host {
            host.reset();
        }
        state.reset(pipeline);
    }
    uploads.clear();
    drop(uploads);
    #[cfg(not(windows))]
    let _ = (this, pipeline);
    S_OK
}

/// A resource barrier as titles pass it: type, flags, then a resource and
/// either a subresource and two states (transition) or a second resource
/// (aliasing). The same layout as the host's.
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct Barrier {
    kind: u32,
    flags: u32,
    first: This,
    second: u64,
    last: u64,
}

/// The barrier on host resources, or `None` if it names a resource the host
/// GPU does not have (buffers so far).
#[cfg(windows)]
fn host_barrier(list: &crate::host::HostList, b: &Barrier) -> Option<Barrier> {
    use windows::core::Interface;
    let host = |r: This| crate::resource::host_resource(r).map(|h| h.as_raw().cast_const().cast());
    match b.kind {
        0 => {
            // A split barrier's first half: its second half transitions.
            const BEGIN_ONLY: u32 = 1;
            if b.flags & BEGIN_ONLY != 0 {
                return None;
            }
            // shortcut: whole resources, from the state the list tracked
            // (`HostList::transition`); subresources are not told apart.
            let wanted = crate::host::texture_state(b.last as u32);
            let (texture, before) = list.transition(b.first, wanted)?;
            // Normalize both states through legal_state for NVIDIA/D3D12
            // validity (issue #13). Skip the barrier when states are identical
            // after legalization so we never emit an invalid ResourceBarrier.
            let before = crate::host::legal_state(texture, before);
            let after = crate::host::legal_state(texture, wanted);
            if before == after {
                return None;
            }
            Some(Barrier {
                kind: 0,
                flags: 0,
                first: texture.as_raw().cast_const().cast(),
                second: 0xffff_ffff | (u64::from(before) << 32),
                last: u64::from(after),
            })
        }
        1 => Some(Barrier {
            first: if b.first.is_null() {
                b.first
            } else {
                host(b.first)?
            },
            second: if b.second == 0 {
                0
            } else {
                host(b.second as This)? as u64
            },
            ..*b
        }),
        2 => Some(Barrier {
            first: if b.first.is_null() {
                b.first
            } else {
                host(b.first)?
            },
            ..*b
        }),
        _ => None,
    }
}

/// An unordered access barrier on every resource: earlier shader writes
/// finish before later work reads or writes.
const UAV_BARRIER: Barrier = Barrier {
    kind: 2,
    flags: 0,
    first: std::ptr::null(),
    second: 0,
    last: 0,
};
