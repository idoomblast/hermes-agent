from agent.lsp.servers import ServerContext, _resolve_override, _spawn_pyright


def test_path_resolvable_override_keeps_custom_pyright_arguments(monkeypatch, tmp_path):
    monkeypatch.setattr("agent.lsp.servers.shutil.which", lambda command: "/usr/bin/ty" if command == "ty" else None)
    monkeypatch.setattr("agent.lsp.servers._detect_python", lambda root: "/usr/bin/python3")
    monkeypatch.setattr("pm.env_for", lambda package: {"PATH": "/usr/bin"})

    ctx = ServerContext(
        workspace_root=str(tmp_path),
        install_strategy="off",
        binary_overrides={"pyright": ["ty", "server"]},
    )

    assert _resolve_override(ctx, "pyright") == "/usr/bin/ty"
    spec = _spawn_pyright(str(tmp_path), ctx)

    assert spec is not None
    assert spec.command == ["/usr/bin/ty", "server"]


def test_unresolved_override_falls_back_to_default_binary_and_flags(monkeypatch, tmp_path):
    """A stale override must not mask an installed default (or lend it the override's args)."""
    monkeypatch.setattr("agent.lsp.servers.shutil.which",
                        lambda command: "/usr/bin/pyright-langserver" if command == "pyright-langserver" else None)
    monkeypatch.setattr("agent.lsp.servers._detect_python", lambda root: "/usr/bin/python3")
    monkeypatch.setattr("pm.env_for", lambda package: {"PATH": "/usr/bin"})

    ctx = ServerContext(
        workspace_root=str(tmp_path),
        install_strategy="off",
        binary_overrides={"pyright": ["/nonexistent/ty", "server"]},
    )

    spec = _spawn_pyright(str(tmp_path), ctx)

    assert spec is not None
    assert spec.command == ["/usr/bin/pyright-langserver", "--stdio"]


def test_install_fallback_never_gets_unresolved_override_arguments(monkeypatch, tmp_path):
    """Override unresolved AND nothing on PATH: the install result is selected
    with the default ``--stdio`` flag, never the stale override's arguments."""
    monkeypatch.setattr("agent.lsp.servers.shutil.which", lambda command: None)
    monkeypatch.setattr("agent.lsp.servers._detect_python", lambda root: None)
    monkeypatch.setattr("pm.env_for", lambda package: {"PATH": "/usr/bin"})
    monkeypatch.setattr("agent.lsp.install.try_install", lambda pkg, strategy: "/opt/pyright/pyright-langserver")

    ctx = ServerContext(
        workspace_root=str(tmp_path),
        install_strategy="auto",
        binary_overrides={"pyright": ["ty", "server"]},
    )

    spec = _spawn_pyright(str(tmp_path), ctx)

    assert spec is not None
    assert spec.command == ["/opt/pyright/pyright-langserver", "--stdio"]
