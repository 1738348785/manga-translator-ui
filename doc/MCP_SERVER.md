# Manga Translator UI — MCP / Agent 工具层使用指南

本分支（`feat/mcp-agent`）为 Manga Translator UI 提供了**无头页面服务层**（`manga_translator/agent_service.py`）与**零额外依赖的标准 MCP stdio 服务**（`manga_translator/mcp_server.py`），让外部多模态 Agent（Antigravity、Claude Code、Codex、Cursor 等）可以直接读取、校对、修改并秒级重渲本地漫画工程，且与桌面编辑器 100% 兼容。

## 特性概览

- **零额外依赖**：标准库实现 UTF-8 JSON-RPC 2.0 over stdio（OS fd 级隔离 stdout，不受 `colorama` / `tqdm` / Qt / Windows 代码页干扰），现有虚拟环境开箱即用。
- **0 GPU 显存占用**：Phase 1 全部 5 个工具纯 CPU / Qt 离屏渲染，桌面端同时开着也能安全并发。
- **无损工程兼容**：完整保留 `mask_raw`、`mask_is_refined`、`detect_only`、`detect_*` 缓存、`paint_overlay`、`stamp_overlay`、`paste_overlays`、局部富文本样式（`translation_rich`）与原文件缩进，改完自动维护 `translation_map.json` 和 `last_export_dir`，永不覆写原图 / `inpainted` / `editor_base`。
- **路径沙箱**：支持通过 `--allowed-roots` 或环境变量 `MTU_MCP_ALLOWED_ROOTS` 将文件读写严格限制在指定漫画目录内（防 `..` 越界与符号链接逃逸）。

## 快速接入（生成配置）

在项目根目录运行：

```bash
python -m manga_translator.mcp_server --print-config --allowed-roots "D:/manga"
```

将输出的 JSON 片段直接粘贴到你的 MCP 客户端配置（如 Antigravity / Claude Code / Cursor 的 `mcpServers`）：

```json
{
  "mcpServers": {
    "manga-translator-ui": {
      "command": "D:\\manga-translator-ui\\.venv\\Scripts\\python.exe",
      "args": [
        "-m",
        "manga_translator.mcp_server",
        "--allowed-roots",
        "D:\\manga"
      ],
      "cwd": "D:\\manga-translator-ui",
      "env": {
        "PYTHONUTF8": "1",
        "QT_QPA_PLATFORM": "offscreen"
      }
    }
  }
}
```

### 命令行参数与环境变量

| 参数 | 环境变量 | 说明 |
| :--- | :--- | :--- |
| `--allowed-roots DIR [...]` | `MTU_MCP_ALLOWED_ROOTS`（按系统路径分隔符拼接） | 限制允许访问的根目录；未指定时不限制 |
| `--config PATH` | `MTU_MCP_CONFIG_PATH` | 默认使用的 MTU 配置文件（默认自动读取 `config/config.json`） |
| `--output-dir DIR` | `MTU_MCP_OUTPUT_DIR` | 默认渲染输出目录 |
| `--log-level LEVEL` | — | `stderr` 日志级别（默认 `WARNING`） |
| `--print-config` | — | 打印客户端配置 JSON 并退出 |

## 可用工具（Phase 1）

| 工具名 | 作用 |
| :--- | :--- |
| `list_pages` | 按自然页码顺序扫描目录，返回每页状态（`unprocessed` / `detected` / `translated`）、文本框数、蒙版/底图状态及路径（支持直接指向含 `translation_map.json` 的输出目录）。 |
| `get_book_texts` | 一次性导出整本精简文本视图（页码 + `#id` + 原文 + `\n` 译文），极省 Token，适合整本称呼/术语/语气校对。 |
| `inspect_page` | 读取单页结构化区域详情，并在 `manga_translator_work/mcp_previews/` 自动生成高对比度 `#0, #1, ...` 编号叠加预览图；支持 `include_image_data=true` 内联返回 base64 PNG。 |
| `edit_regions` | 原子批量增、删、改区域（`region_id` 统一按批前索引计算）；改译文时对富文本做最小 diff 同步以保留未改动字的样式/Ruby/纵中横；支持简化 `bbox`、`#RRGGBB` / `[r,g,b]` 颜色、`replace_text` 及自动 `.bak` 备份。 |
| `rerender_page` | 复用已有 `inpainted` 底图及画笔/印章/贴片层执行 Qt 离屏秒级重渲，像素与桌面编辑器一致，并同步更新 `translation_map.json` 与 `last_export_dir`。 |

## 复用给内置 Agent

`manga_translator/agent_service.py` 导出的 `AGENT_TOOL_DEFINITIONS`、`get_openai_tool_definitions()` 与 `AgentPageService.call_tool(name, arguments)` 不绑定 MCP 传输层，后续可直接复用给软件内置 OpenAI / Gemini Function Calling Agent。
