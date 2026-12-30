//! Memory that has been freed but not yet given back.

/// Give the memory freed so far back to the system, which glibc would keep for
/// each thread that took it. Reading or meshing a large model frees several
/// times what it leaves in use.
pub fn release_freed_memory() {
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    {
        unsafe extern "C" {
            fn malloc_trim(pad: usize) -> i32;
        }
        // SAFETY: glibc's own function, which any thread may call at any time.
        unsafe {
            malloc_trim(0);
        }
    }
}
