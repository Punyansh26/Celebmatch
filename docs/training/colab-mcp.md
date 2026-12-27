[CelebMatch](../README.md) · [Section index](README.md)

# Colab MCP · How the training bridge would work

**Proposed for supervised training.** [Google's Colab MCP server](https://github.com/googlecolab/colab-mcp) connects a local agent to a live Colab browser tab. Python training runs on the selected Colab runtime. The bridge itself supplies no compute.

**Project boundary** · The current repository instructions prohibit connected MCP servers and limit external accounts. Colab is the requested future training exception. Use the bridge only under an explicit Colab-specific authorization for the training session with a verified RTX or Punyansh account. Do not assume unrelated connectors are authorized. The [manual notebook procedure](google-colab.md) remains usable independently of this bridge.

## Local preflight

The inspected client configurations reference `colab-mcp` but the executable was absent and the connection tool was unavailable. Registration alone is insufficient. The [server package](https://github.com/googlecolab/colab-mcp/blob/main/pyproject.toml) requires Python 3.13 or later at review time. Keep this host tool isolated from the Python 3.12 AIML notebook environment.

```bash
command -v uv
command -v colab-mcp
```

For an authorized future setup, the upstream source can be installed as an isolated tool with `uv tool install --python 3.13 git+https://github.com/googlecolab/colab-mcp`. Review and record the selected revision before installation. Check `colab-mcp --help` and confirm that the configured executable path matches the installed one. Restart the MCP client after configuration changes.

## Connection sequence

1. Confirm the default browser's active Google profile. Stop if it belongs to another account. Review the notebook and any sensitive state before sharing control.
2. Start the server and call `open_colab_browser_connection`. Keep the newly opened tab alive. The connection waits up to 60 seconds in the documented bridge version.
3. Once connected, refresh the tool list. Discover actual notebook actions and schemas from the live session. Confirm the target working notebook and runtime before editing a cell.
4. Run a device check, one dataset sample and one training step in sequence. Inspect output after each step. Preserve the [run record](experiment-tracking.md) and verify checkpoints outside temporary runtime storage.
5. Save results before ending the session. Keep browser connection URLs, credentials and tokens out of screenshots and logs.

A timeout calls for checking sign-in and browser prompts. A busy-server response can mean a second tab is competing for the same bridge. After disconnection, restart the server if needed, reconnect and inspect state before repeating a cell. Never start a second fit blindly.
