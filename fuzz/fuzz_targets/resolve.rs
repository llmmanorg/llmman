#![no_main]

use libfuzzer_sys::fuzz_target;

// Fuzzes shortnames::resolve via fuzz_check_resolve: no panic on any input,
// and its Ok/Err matches validate_reference()'s.
fuzz_target!(|data: &[u8]| {
    let Ok(s) = std::str::from_utf8(data) else {
        return;
    };
    llmman::shortnames::fuzz_check_resolve(s);
});
