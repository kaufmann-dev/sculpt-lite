fn main() {
    println!("cargo:rerun-if-changed=assets/sculpt-lite.ico");
    #[cfg(windows)]
    if std::env::var_os("CARGO_CFG_WINDOWS").is_some() {
        let mut res = winresource::WindowsResource::new();
        res.set_icon("assets/sculpt-lite.ico")
            .set("ProductName", "SculptLite")
            .set("FileDescription", "Native focused STL mesh sculpting tool")
            .set("OriginalFilename", "sculpt-lite.exe")
            .set("InternalName", "sculpt-lite")
            .set("LegalCopyright", "Copyright David Kaufmann");
        res.compile()
            .expect("failed to compile Windows icon and version resources");
    }
}
