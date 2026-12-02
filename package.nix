# The CLI is stdlib-only Python. The wrapper pins the interpreter but leaves the
# caller's PATH untouched, so llama-server discovery and the host's tools keep
# their existing behavior.
{
  lib,
  writeShellScriptBin,
  python3,
}:
let
  wrapper = writeShellScriptBin "rag-search" ''
    exec ${python3}/bin/python3 ${./rag-search} "$@"
  '';
in
wrapper.overrideAttrs (_: {
  meta = {
    description = "Local vector search over Markdown notes";
    homepage = "https://github.com/neg-serg/rag-search";
    license = lib.licenses.mit;
    platforms = lib.platforms.linux;
    maintainers = [ ];
    mainProgram = "rag-search";
  };
})
