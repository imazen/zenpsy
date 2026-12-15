#[test]
fn public_api_surface_docs_are_current() {
    zenutils_apidoc::ApiDoc::new()
        .workspace_dir("..")
        .no_file_meta_header()
        .no_autotraits_summary()
        .run();
}
