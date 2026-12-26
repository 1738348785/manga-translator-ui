"""Tests for headless AgentPageService and zero-dependency MCP stdio server."""

from __future__ import annotations

import base64
import io
import json
import os
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "desktop_qt_ui") not in sys.path:
    sys.path.insert(0, str(ROOT / "desktop_qt_ui"))

from manga_translator.agent_service import (  # noqa: E402
    AGENT_TOOL_DEFINITIONS,
    AgentPageService,
    encode_image_preview_base64,
    get_openai_tool_definitions,
)
from manga_translator.mcp_server import (  # noqa: E402
    ERR_INVALID_PARAMS,
    ERR_METHOD_NOT_FOUND,
    ERR_PARSE_ERROR,
    MangaTranslatorMcpServer,
    build_client_config_snippet,
)
from manga_translator.utils.path_manager import (  # noqa: E402
    get_inpainted_path,
    get_json_path,
)


def _make_png(path: Path, size=(320, 420), color=(240, 240, 240), mode="RGB") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new(mode, size, color)
    img.save(path, format="PNG")
    img.close()
    return path


def _make_b64_mask(height: int, width: int, rect=(40, 40, 140, 180)) -> str:
    mask = np.zeros((height, width), dtype=np.uint8)
    x1, y1, x2, y2 = rect
    mask[y1:y2, x1:x2] = 255
    ok, buf = cv2.imencode(".png", mask)
    assert ok
    return base64.b64encode(buf.tobytes()).decode("ascii")


def _make_b64_rgba_overlay(height: int, width: int, rect=(10, 10, 40, 40), rgba=(255, 0, 0, 255)) -> str:
    arr = np.zeros((height, width, 4), dtype=np.uint8)
    x1, y1, x2, y2 = rect
    arr[y1:y2, x1:x2] = rgba
    bgra = cv2.cvtColor(arr, cv2.COLOR_RGBA2BGRA)
    ok, buf = cv2.imencode(".png", bgra)
    assert ok
    return base64.b64encode(buf.tobytes()).decode("ascii")


def _make_region(
    *,
    x1=40.0,
    y1=40.0,
    x2=140.0,
    y2=180.0,
    text="原文",
    translation="你好[BR]世界",
    font_size=22,
    direction="v",
    fg_colors=None,
    bg_colors=None,
    extra=None,
) -> dict:
    cx = (x1 + x2) / 2.0
    cy = (y1 + y2) / 2.0
    region = {
        "lines": [[[x1, y1], [x2, y1], [x2, y2], [x1, y2]]],
        "center": [cx, cy],
        "minX": x1,
        "minY": y1,
        "texts": [text],
        "text": text,
        "translation": translation,
        "translation_raw": translation,
        "angle": 0,
        "font_size": font_size,
        "fg_colors": fg_colors if fg_colors is not None else [10, 10, 10],
        "bg_colors": bg_colors if bg_colors is not None else [255, 255, 255],
        "direction": direction,
        "alignment": "center",
        "target_lang": "CHS",
        "source_lang": "ja",
        "line_spacing": 1.0,
        "letter_spacing": 1.0,
        "stroke_width": 0.07,
        "prob": 0.98,
        "font_family": "",
    }
    if extra:
        region.update(extra)
    return region


def _write_page_json(
    image_path: Path,
    regions: list[dict],
    *,
    indent: int = 4,
    extra_page_fields: dict | None = None,
) -> Path:
    json_path = Path(get_json_path(str(image_path), create_dir=True))
    page = {
        "regions": regions,
        "original_width": 320,
        "original_height": 420,
        "mask_raw": _make_b64_mask(420, 320),
        "mask_is_refined": True,
    }
    if extra_page_fields:
        page.update(extra_page_fields)
    payload = {os.path.abspath(str(image_path)): page}
    json_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=indent),
        encoding="utf-8",
    )
    return json_path


# ─── list_pages & get_book_texts ───


def test_list_pages_natural_sort_status_and_translation_map(tmp_path: Path):
    book_dir = tmp_path / "book"
    out_dir = tmp_path / "output"
    out_dir.mkdir()

    p1 = _make_png(book_dir / "page_1.png")
    p2 = _make_png(book_dir / "page_2.png")
    p10 = _make_png(book_dir / "page_10.png")

    # page_1: translated + inpainted + rendered mapped via translation_map.json
    _write_page_json(p1, [_make_region(text="こんにちは", translation="你好[BR]世界")])
    _make_png(Path(get_inpainted_path(str(p1), create_dir=True)), color=(250, 250, 250))
    rendered_p1 = _make_png(out_dir / "page_1.png", color=(230, 230, 230))
    (out_dir / "translation_map.json").write_text(
        json.dumps({str(rendered_p1): str(p1)}, ensure_ascii=False),
        encoding="utf-8",
    )

    # page_2: detect_only draft
    _write_page_json(
        p2,
        [_make_region(text="", translation="")],
        extra_page_fields={"detect_only": True, "mask_raw": None, "mask_is_refined": False},
    )

    # page_10: unprocessed (no JSON)

    service = AgentPageService(allowed_roots=[str(tmp_path)])
    res = service.list_pages(str(book_dir), output_dir=str(out_dir))

    assert res["page_count"] == 3
    assert [p["name"] for p in res["pages"]] == ["page_1.png", "page_2.png", "page_10.png"]
    assert res["summary"] == {"translated": 1, "detected": 1, "unprocessed": 1}
    assert res["pages"][0]["status"] == "translated"
    assert res["pages"][0]["has_inpainted"] is True
    assert res["pages"][0]["has_mask"] is True
    assert Path(res["pages"][0]["rendered_path"]) == rendered_p1
    assert res["pages"][1]["status"] == "detected"
    assert res["pages"][1]["translated_region_count"] == 0
    assert res["pages"][2]["status"] == "unprocessed"

    # Pointing get_book_texts at source dir skips empty pages by default and normalizes [BR] -> \n
    book_texts = service.get_book_texts(str(book_dir), output_dir=str(out_dir))
    assert book_texts["page_count"] == 3
    assert book_texts["pages_with_regions"] == 2
    assert book_texts["total_regions"] == 2
    assert book_texts["pages"][0]["regions"][0]["translation"] == "你好\n世界"
    assert "[BR]" not in book_texts["pages"][0]["regions"][0]["translation"]

    # Pointing list_pages directly at output_dir with translation_map.json resolves source_path
    out_listing = service.list_pages(str(out_dir))
    assert out_listing["page_count"] == 1
    assert Path(out_listing["pages"][0]["source_path"]) == p1
    assert Path(out_listing["pages"][0]["rendered_path"]) == rendered_p1


# ─── inspect_page & numbered overlay ───


def test_inspect_page_generates_numbered_overlay_and_reads_editor_colors(tmp_path: Path):
    book_dir = tmp_path / "manga"
    p1 = _make_png(book_dir / "01.png", size=(400, 500), color=(30, 30, 30))
    _write_page_json(
        p1,
        [
            _make_region(
                x1=40,
                y1=50,
                x2=150,
                y2=200,
                text="おはよう",
                translation="早上好",
                direction="vertical",
                fg_colors=None,
                bg_colors=[0, 0, 0],
                extra={
                    "font_color": "#ff3366",
                    "fg_colors": None,
                    "has_custom_white_frame": True,
                    "white_frame_rect_local": [-60.0, -80.0, 60.0, 80.0],
                },
            ),
            _make_region(
                x1=160,
                y1=60,
                x2=280,
                y2=190,
                text="こんばんは",
                translation="晚上好",
                direction="h",
            ),
        ],
    )

    service = AgentPageService(allowed_roots=[str(tmp_path)])
    inspected = service.inspect_page(str(p1), draw_overlay=True, overlay_on="auto", include_image_data=True)

    assert inspected["status"] == "translated"
    assert inspected["image_size"] == [400, 500]
    assert inspected["region_count"] == 2
    assert inspected["overlay_base_used"] == "source"
    assert inspected["overlay_path"] and os.path.isfile(inspected["overlay_path"])
    assert "mcp_previews" in inspected["overlay_path"]
    assert inspected["_mcp_image_paths"] == [inspected["overlay_path"]]

    r0 = inspected["regions"][0]
    assert r0["region_id"] == 0
    assert r0["direction"] == "v"
    assert r0["fg_color"] == "#ff3366"
    assert r0["bg_color"] == "#000000"
    assert r0["has_custom_white_frame"] is True
    assert r0["bbox"] != r0["source_bbox"]

    # Overlay image must actually differ visually from the dark uniform base
    with Image.open(inspected["overlay_path"]) as ov_img:
        ov_arr = np.asarray(ov_img)
    assert ov_arr.shape[:2] == (500, 400)
    assert int(ov_arr.max()) > 200  # bright white halo & labels drawn on dark background

    # Preview base64 encoding respects max_side
    encoded = encode_image_preview_base64(inspected["overlay_path"], max_side=250)
    assert encoded["mime_type"] == "image/png"
    assert max(encoded["width"], encoded["height"]) == 250
    assert len(base64.b64decode(encoded["data_base64"])) > 100


# ─── edit_regions: lossless, rich text, atomic batch, bbox, detect_only ───


def test_edit_regions_lossless_rich_text_sync_and_atomic_batch(tmp_path: Path):
    book_dir = tmp_path / "manga"
    p1 = _make_png(book_dir / "01.png")

    rich_doc = {
        "format": "richtext.v1",
        "blocks": [
            {
                "type": "paragraph",
                "inlines": [
                    {"type": "text", "text": "伊莉丝", "style": {"bold": True, "color": "#ff0000"}},
                    {"type": "text", "text": "你好", "style": {}},
                ],
            }
        ],
    }
    mask_b64 = _make_b64_mask(420, 320)
    paint_b64 = _make_b64_rgba_overlay(420, 320)
    paste_item = [
        {
            "id": "p1",
            "name": "patch",
            "z": 0,
            "visible": True,
            "opacity": 1.0,
            "center_x": 100.0,
            "center_y": 100.0,
            "width": 20.0,
            "height": 20.0,
            "rotation": 0.0,
            "flip_h": False,
            "flip_v": False,
            "image": _make_b64_rgba_overlay(20, 20, rect=(0, 0, 20, 20), rgba=(0, 255, 0, 255)),
        }
    ]
    json_path = _write_page_json(
        p1,
        [
            _make_region(
                x1=20,
                y1=20,
                x2=100,
                y2=140,
                translation="伊莉丝你好",
                extra={"translation_rich": rich_doc},
            ),
            _make_region(x1=120, y1=20, x2=180, y2=90, translation="拟声词"),
            _make_region(
                x1=200,
                y1=20,
                x2=290,
                y2=160,
                translation="第三句",
                extra={
                    "white_frame_quad_local": [[-40, -60], [40, -60], [45, 60], [-45, 60]],
                    "has_custom_white_frame": True,
                },
            ),
        ],
        indent=2,
        extra_page_fields={
            "mask_raw": mask_b64,
            "paint_overlay": paint_b64,
            "paste_overlays": paste_item,
            "upscale_ratio": 2,
            "colorizer": "mc2",
            "last_export_dir": str(tmp_path / "exports"),
        },
    )

    service = AgentPageService(allowed_roots=[str(tmp_path)])
    result = service.edit_regions(
        str(p1),
        operations=[
            # Update #0 text (suffix change only -> bold red on "伊莉丝" preserved!) + colors + size
            {
                "action": "update",
                "region_id": 0,
                "translation": "伊莉丝再见",
                "font_size": 28,
                "fg_color": "#112233",
                "bg_color": [250, 250, 250],
                "stroke_width": 0.12,
                "direction": "horizontal",
            },
            # Delete #1 (SFX false positive) in the same batch!
            {"region_id": 1, "delete": True},
            # Update #2 (pre-edit index!) bbox -> clears stale perspective quad & updates frame
            {"region_id": 2, "bbox": [180, 40, 300, 220]},
            # Add new region
            {"add": {"bbox": [30, 250, 140, 360], "translation": "补框译文\n第二行"}},
        ],
        backup=True,
    )

    assert result["changed"] is True
    assert result["region_count_before"] == 3
    assert result["region_count_after"] == 3
    assert result["deleted"] == [1]
    assert len(result["added"]) == 1
    assert result["added"][0]["region_id"] == 2
    assert result["backup_path"] == str(json_path) + ".bak"
    assert os.path.isfile(result["backup_path"])

    saved_raw = json_path.read_text(encoding="utf-8")
    # Preserved original indent=2
    assert '\n  "' in saved_raw
    saved = json.loads(saved_raw)
    page = next(iter(saved.values()))

    # Lossless metadata preservation
    assert page["mask_raw"] == mask_b64
    assert page["mask_is_refined"] is True
    assert page["paint_overlay"] == paint_b64
    assert page["paste_overlays"] == paste_item
    assert page["original_width"] == 320
    assert page["original_height"] == 420
    assert page["upscale_ratio"] == 2
    assert page["colorizer"] == "mc2"
    assert page["last_export_dir"] == str(tmp_path / "exports")

    regions = page["regions"]
    assert len(regions) == 3

    # Region 0: rich text style preserved on untouched prefix, colors consistent
    r0 = regions[0]
    assert r0["translation"] == "伊莉丝再见"
    assert r0["font_size"] == 28
    assert r0["fg_colors"] == [17, 34, 51]
    assert r0["font_color"] == "#112233"
    assert "fg_color" not in r0
    assert r0["bg_colors"] == [250, 250, 250]
    assert "bg_color" not in r0
    assert r0["direction"] == "h"
    assert r0["stroke_width"] == pytest.approx(0.12)
    assert "translation_rich" in r0
    inlines = r0["translation_rich"]["blocks"][0]["inlines"]
    assert any(
        item.get("text") == "伊莉丝" and item.get("style", {}).get("bold") is True
        for item in inlines
    )

    # Former Region 2 is now index 1 with updated bbox & cleared quad
    r1 = regions[1]
    assert r1["translation"] == "第三句"
    assert r1["center"] == [240.0, 130.0]
    assert r1["white_frame_rect_local"] == [-60.0, -90.0, 60.0, 90.0]
    assert r1["has_custom_white_frame"] is True
    assert "white_frame_quad_local" not in r1

    # Newly added region at index 2
    r2 = regions[2]
    assert r2["translation"] == "补框译文[BR]第二行"
    assert r2["center"] == [85.0, 305.0]
    assert r2["font_color"] == "#000000"


def test_edit_regions_is_atomic_on_validation_error(tmp_path: Path):
    book_dir = tmp_path / "manga"
    p1 = _make_png(book_dir / "01.png")
    json_path = _write_page_json(p1, [_make_region(translation="原始译文")])
    original_bytes = json_path.read_bytes()

    service = AgentPageService(allowed_roots=[str(tmp_path)])

    # Conflict: update + delete same region_id
    with pytest.raises(ValueError, match="both update and delete"):
        service.edit_regions(
            str(p1),
            operations=[
                {"region_id": 0, "translation": "新译文"},
                {"region_id": 0, "delete": True},
            ],
        )
    assert json_path.read_bytes() == original_bytes

    # Out-of-range region_id
    with pytest.raises(ValueError, match="out of range"):
        service.edit_regions(str(p1), operations=[{"region_id": 5, "font_size": 20}])
    assert json_path.read_bytes() == original_bytes

    # Bad color on second op must not commit first op
    with pytest.raises(ValueError, match="Invalid"):
        service.edit_regions(
            str(p1),
            operations=[
                {"region_id": 0, "translation": "修改1"},
                {"add": {"bbox": [10, 10, 50, 50], "fg_color": "not-a-color"}},
            ],
        )
    assert json_path.read_bytes() == original_bytes


def test_edit_regions_detect_only_preserves_detect_flag_and_caches(tmp_path: Path):
    book_dir = tmp_path / "manga"
    p1 = _make_png(book_dir / "01.png")
    json_path = _write_page_json(
        p1,
        [_make_region(text="", translation=""), _make_region(x1=150, y1=50, x2=250, y2=150, text="", translation="")],
        extra_page_fields={
            "detect_only": True,
            "mask_raw": None,
            "mask_is_refined": False,
            "detect_mask_raw": "abc",
            "detect_panels": [[0, 0, 320, 420]],
        },
    )

    service = AgentPageService(allowed_roots=[str(tmp_path)])
    res = service.edit_regions(
        str(p1),
        operations=[
            {"region_id": 0, "delete": True},
            {"region_id": 1, "bbox": [160, 60, 260, 180]},
        ],
    )
    assert res["region_count_after"] == 1
    page = next(iter(json.loads(json_path.read_text(encoding="utf-8")).values()))
    assert page["detect_only"] is True
    assert page["detect_mask_raw"] == "abc"
    assert page["detect_panels"] == [[0, 0, 320, 420]]
    # Detect-only bbox update must NOT inject custom white frame fields
    assert "white_frame_rect_local" not in page["regions"][0]
    assert "has_custom_white_frame" not in page["regions"][0]


# ─── rerender_page: real offscreen Qt render + safety guards ───


def test_rerender_page_uses_inpainted_base_composites_overlays_and_protects_source(tmp_path: Path):
    book_dir = tmp_path / "manga"
    out_dir = tmp_path / "rendered"
    p1 = _make_png(book_dir / "01.png", size=(360, 480), color=(200, 200, 200))
    source_bytes = p1.read_bytes()

    inpainted_path = Path(get_inpainted_path(str(p1), create_dir=True))
    _make_png(inpainted_path, size=(360, 480), color=(255, 255, 255))
    inpainted_bytes = inpainted_path.read_bytes()

    # Add a red paint_overlay square at top-left (10..30, 10..30)
    paint_b64 = _make_b64_rgba_overlay(480, 360, rect=(10, 10, 30, 30), rgba=(255, 0, 0, 255))
    _write_page_json(
        p1,
        [
            _make_region(
                x1=80,
                y1=120,
                x2=280,
                y2=260,
                translation="测试渲染",
                font_size=32,
                direction="h",
                fg_colors=[0, 0, 0],
                bg_colors=[255, 255, 255],
            )
        ],
        extra_page_fields={"paint_overlay": paint_b64},
    )

    # Config intentionally sets remote AI renderer to verify rerender_page forces local default renderer
    cfg_path = tmp_path / "test_config.json"
    cfg_path.write_text(
        json.dumps({"render": {"renderer": "openai_renderer"}, "cli": {"save_quality": 95}}),
        encoding="utf-8",
    )

    service = AgentPageService(allowed_roots=[str(tmp_path)])

    # Safety guard: refusing to overwrite raw source image
    with pytest.raises(ValueError, match="Refusing to overwrite"):
        service.rerender_page(str(p1), output_path=str(p1), config_path=str(cfg_path))

    res = service.rerender_page(
        str(p1),
        output_dir=str(out_dir),
        config_path=str(cfg_path),
        draw_overlay=True,
        include_image_data=True,
    )

    assert res["used_inpainted_base"] is True
    assert res["rendered_regions"] == 1
    assert res["skipped_regions"] == 0
    assert res["image_size"] == [360, 480]
    assert Path(res["output_path"]).parent == out_dir
    assert os.path.isfile(res["output_path"])
    assert res["overlay_path"] and os.path.isfile(res["overlay_path"])

    # Source & inpainted base must be completely untouched
    assert p1.read_bytes() == source_bytes
    assert inpainted_path.read_bytes() == inpainted_bytes

    with Image.open(res["output_path"]) as rendered:
        arr = np.asarray(rendered.convert("RGB"))
    assert arr.shape == (480, 360, 3)
    # Paint overlay composited at (15, 15)
    assert arr[15, 15, 0] > 240 and arr[15, 15, 1] < 15 and arr[15, 15, 2] < 15
    # Dark text glyphs rendered inside the text box area on the white inpainted background
    text_crop = arr[100:280, 60:300]
    assert int(text_crop.min()) < 80


def test_allowed_roots_blocks_traversal_and_outside_paths(tmp_path: Path):
    allowed = tmp_path / "allowed"
    outside = tmp_path / "outside"
    p_allowed = _make_png(allowed / "a.png")
    p_outside = _make_png(outside / "secret.png")

    service = AgentPageService(allowed_roots=[str(allowed)])
    assert service.list_pages(str(allowed))["page_count"] == 1

    with pytest.raises(PermissionError):
        service.list_pages(str(outside))
    with pytest.raises(PermissionError):
        service.inspect_page(str(p_outside))
    with pytest.raises(PermissionError):
        service.inspect_page(str(allowed / ".." / "outside" / "secret.png"))
    # Allowed path works
    assert service.inspect_page(str(p_allowed), draw_overlay=False)["status"] == "unprocessed"


# ─── MCP Server Protocol & Real Subprocess Stdio Test ───


def test_mcp_server_protocol_handlers_and_openai_tool_schema(tmp_path: Path):
    book_dir = tmp_path / "manga"
    p1 = _make_png(book_dir / "01.png")
    _write_page_json(p1, [_make_region(translation="测试文本")])

    service = AgentPageService(allowed_roots=[str(tmp_path)])
    server = MangaTranslatorMcpServer(service)

    # OpenAI wrapper matches AGENT_TOOL_DEFINITIONS
    oa_tools = get_openai_tool_definitions()
    assert [t["function"]["name"] for t in oa_tools] == [t["name"] for t in AGENT_TOOL_DEFINITIONS]

    # initialize negotiation
    init_resp = server.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {"protocolVersion": "2025-03-26", "capabilities": {}, "clientInfo": {"name": "test"}},
        }
    )
    assert init_resp["result"]["protocolVersion"] == "2025-03-26"
    assert init_resp["result"]["serverInfo"]["name"] == "manga-translator-ui"

    # notifications produce NO response
    assert server.handle_message({"jsonrpc": "2.0", "method": "notifications/initialized"}) is None
    assert server.initialized is True

    # ping & tools/list
    assert server.handle_message({"jsonrpc": "2.0", "id": 2, "method": "ping"})["result"] == {}
    list_resp = server.handle_message({"jsonrpc": "2.0", "id": 3, "method": "tools/list"})
    tool_names = [t["name"] for t in list_resp["result"]["tools"]]
    assert tool_names == ["list_pages", "get_book_texts", "inspect_page", "edit_regions", "rerender_page"]

    # tools/call with include_image_data=True attaches ImageContent
    call_resp = server.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {
                "name": "inspect_page",
                "arguments": {"image_path": str(p1), "include_image_data": True},
            },
        }
    )
    assert call_resp["result"]["isError"] is False
    content = call_resp["result"]["content"]
    assert content[0]["type"] == "text"
    assert content[1]["type"] == "image"
    assert content[1]["mimeType"] == "image/png"
    assert len(base64.b64decode(content[1]["data"])) > 100

    # Tool error returns isError=True without crashing server
    err_call = server.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 5,
            "method": "tools/call",
            "params": {"name": "inspect_page", "arguments": {"image_path": str(tmp_path / "missing.png")}},
        }
    )
    assert err_call["result"]["isError"] is True
    assert "FileNotFoundError" in err_call["result"]["content"][0]["text"]

    # Protocol errors
    unknown_tool = server.handle_message(
        {"jsonrpc": "2.0", "id": 6, "method": "tools/call", "params": {"name": "does_not_exist"}}
    )
    assert unknown_tool["error"]["code"] == ERR_INVALID_PARAMS

    unknown_method = server.handle_message({"jsonrpc": "2.0", "id": 7, "method": "nope/method"})
    assert unknown_method["error"]["code"] == ERR_METHOD_NOT_FOUND

    # Stream parse error handling
    in_buf = io.BytesIO(b"{not-valid-json\n" + json.dumps({"jsonrpc": "2.0", "id": 8, "method": "ping"}).encode("utf-8") + b"\n")
    out_buf = io.BytesIO()
    assert server.serve_streams(in_buf, out_buf) == 0
    out_lines = [json.loads(line.decode("utf-8")) for line in out_buf.getvalue().splitlines()]
    assert out_lines[0]["error"]["code"] == ERR_PARSE_ERROR
    assert out_lines[1]["id"] == 8 and out_lines[1]["result"] == {}

    # Client config snippet sanity
    snippet = build_client_config_snippet(allowed_roots=[str(tmp_path)])
    assert "manga-translator-ui" in snippet["mcpServers"]
    assert "-m" in snippet["mcpServers"]["manga-translator-ui"]["args"]


def test_mcp_server_real_subprocess_stdio_end_to_end(tmp_path: Path):
    """Spawn `python -m manga_translator.mcp_server` over real stdio pipes with CJK/Unicode."""
    book_dir = tmp_path / "漫画测试"
    out_dir = tmp_path / "输出"
    p1 = _make_png(book_dir / "01_日本語.png", size=(320, 420), color=(240, 240, 240))
    _make_png(Path(get_inpainted_path(str(p1), create_dir=True)), size=(320, 420), color=(255, 255, 255))
    _write_page_json(p1, [_make_region(text="おはよう", translation="早安")])

    env = dict(os.environ)
    env.pop("PYTHONUTF8", None)  # Explicitly prove UTF-8 stdio works even without PYTHONUTF8
    env["PYTHONPATH"] = str(ROOT)

    requests = [
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {"protocolVersion": "2025-03-26", "capabilities": {}, "clientInfo": {"name": "pytest"}},
        },
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {
                "name": "edit_regions",
                "arguments": {
                    "image_path": str(p1),
                    "operations": [{"region_id": 0, "translation": "早上好！\nイリス"}],
                },
            },
        },
        {
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {
                "name": "rerender_page",
                "arguments": {"image_path": str(p1), "output_dir": str(out_dir)},
            },
        },
    ]
    stdin_payload = ("\n".join(json.dumps(r, ensure_ascii=False) for r in requests) + "\n").encode("utf-8")

    proc = subprocess.run(
        [sys.executable, "-m", "manga_translator.mcp_server", "--allowed-roots", str(tmp_path)],
        input=stdin_payload,
        capture_output=True,
        cwd=str(ROOT),
        env=env,
        timeout=60,
        check=False,
    )
    assert proc.returncode == 0, f"stderr:\n{proc.stderr.decode('utf-8', errors='replace')}"

    # Every single stdout line must be pure JSON-RPC with ZERO stray logs/colorama/tqdm text
    raw_lines = [line for line in proc.stdout.splitlines() if line.strip()]
    assert len(raw_lines) == 4, f"Expected 4 responses, got {len(raw_lines)}; stdout={proc.stdout!r}"
    responses = [json.loads(line.decode("utf-8")) for line in raw_lines]
    assert [r["id"] for r in responses] == [1, 2, 3, 4]
    assert responses[1]["result"]["tools"][0]["name"] == "list_pages"

    edit_payload = json.loads(responses[2]["result"]["content"][0]["text"])
    assert responses[2]["result"]["isError"] is False
    assert edit_payload["changed"] is True

    render_payload = json.loads(responses[3]["result"]["content"][0]["text"])
    assert responses[3]["result"]["isError"] is False
    assert os.path.isfile(render_payload["output_path"])


# ─── Independent Review Regression Tests (P0 / P1 / P2) ───


def test_p0_1_noop_translation_preserves_rich_text_and_p1_3_prefix_insertion_no_ruby_bleed(tmp_path: Path):
    book_dir = tmp_path / "manga"
    p1 = _make_png(book_dir / "01.png")
    ruby_doc = {
        "format": "richtext.v1",
        "blocks": [
            {
                "type": "paragraph",
                "inlines": [
                    {
                        "type": "ruby",
                        "base": [{"type": "text", "text": "伊莉丝", "style": {"bold": True}}],
                        "text": [{"type": "text", "text": "イリス", "style": {}}],
                    },
                    {"type": "text", "text": "你好", "style": {}},
                ],
            }
        ],
    }
    json_path = _write_page_json(
        p1,
        [_make_region(translation="伊莉丝你好", extra={"translation_rich": ruby_doc})],
    )
    service = AgentPageService(allowed_roots=[str(tmp_path)])

    # P0-1: echoing identical translation alongside font_size must NOT destroy translation_rich
    res_noop = service.edit_regions(
        str(p1),
        operations=[{"region_id": 0, "translation": "伊莉丝你好", "font_size": 30}],
    )
    assert res_noop["updated"] == [{"region_id": 0, "fields": ["font_size"]}]
    page = next(iter(json.loads(json_path.read_text(encoding="utf-8")).values()))
    assert page["regions"][0]["translation_rich"] == ruby_doc

    # P1-3: pure prefix insertion before ruby node must NOT duplicate ruby/bold onto prefix
    service.edit_regions(
        str(p1),
        operations=[{"region_id": 0, "translation": "喂，伊莉丝你好"}],
    )
    page2 = next(iter(json.loads(json_path.read_text(encoding="utf-8")).values()))
    inlines = page2["regions"][0]["translation_rich"]["blocks"][0]["inlines"]
    ruby_nodes = [node for node in inlines if node.get("type") == "ruby"]
    assert len(ruby_nodes) == 1
    assert "".join(r["text"] for r in ruby_nodes[0]["base"]) == "伊莉丝"
    assert inlines[0]["type"] == "text"
    assert inlines[0]["text"] == "喂，"
    assert not inlines[0].get("style")

    # replace_text preserves rich text on untouched parts; clear_rich_text removes it
    service.edit_regions(
        str(p1),
        operations=[{"region_id": 0, "replace_text": {"pattern": "你好", "replace": "早安"}}],
    )
    page3 = next(iter(json.loads(json_path.read_text(encoding="utf-8")).values()))
    assert page3["regions"][0]["translation"] == "喂，伊莉丝早安"
    assert any(
        n.get("type") == "ruby"
        for n in page3["regions"][0]["translation_rich"]["blocks"][0]["inlines"]
    )

    service.edit_regions(str(p1), operations=[{"region_id": 0, "clear_rich_text": True}])
    page4 = next(iter(json.loads(json_path.read_text(encoding="utf-8")).values()))
    assert "translation_rich" not in page4["regions"][0]


def test_p0_2_sandbox_blocks_outside_translation_map_last_export_dir_and_protected_overwrites(tmp_path: Path):
    allowed = tmp_path / "allowed"
    outside = tmp_path / "outside"
    out_dir = allowed / "out"
    out_dir.mkdir(parents=True)

    p_in = _make_png(allowed / "01.png")
    p_out_secret = _make_png(outside / "secret.png", color=(10, 20, 30))
    _write_page_json(p_out_secret, [_make_region(translation="机密文本")])
    outside_rendered = _make_png(outside / "01.png", color=(99, 88, 77))

    # Malicious last_export_dir pointing outside allowed_roots
    _write_page_json(
        p_in,
        [_make_region(translation="公开译文")],
        extra_page_fields={"last_export_dir": str(outside)},
    )
    inp_path = Path(get_inpainted_path(str(p_in), create_dir=True))
    _make_png(inp_path, color=(255, 255, 255))

    # Malicious translation_map.json inside allowed/out pointing to outside/secret.png
    fake_out_img = _make_png(out_dir / "secret.png")
    (out_dir / "translation_map.json").write_text(
        json.dumps({str(fake_out_img): str(p_out_secret)}, ensure_ascii=False),
        encoding="utf-8",
    )

    service = AgentPageService(allowed_roots=[str(allowed)])

    # inspect_page must NOT expose or read outside/01.png via last_export_dir
    insp = service.inspect_page(str(p_in), overlay_on="auto")
    assert insp["rendered_path"] is None
    assert insp["overlay_base_used"] == "source"

    # list_pages on allowed/out must NOT leak outside/secret.png JSON text
    listed = service.list_pages(str(out_dir))
    assert listed["pages"][0]["status"] == "unprocessed"
    assert Path(listed["pages"][0]["source_path"]) != p_out_secret
    texts = service.get_book_texts(str(out_dir))
    assert texts["total_regions"] == 0

    # rerender_page must refuse overwriting inpainted base too
    with pytest.raises(ValueError, match="Refusing to overwrite"):
        service.rerender_page(str(p_in), output_path=str(inp_path))

    # Fail-closed on empty allowed_roots strings
    with pytest.raises(ValueError, match="no valid directory paths"):
        AgentPageService(allowed_roots=["", "   "])

    # Explicit nonexistent default_config_path fails loudly rather than silently falling back
    bad_cfg_svc = AgentPageService(
        allowed_roots=[str(allowed)],
        default_config_path=str(allowed / "missing_config.json"),
    )
    with pytest.raises(FileNotFoundError):
        bad_cfg_svc.rerender_page(str(p_in), output_dir=str(out_dir))


def test_p0_3_rerender_inside_running_event_loop_and_concurrent_async(tmp_path: Path):
    import asyncio

    book_dir = tmp_path / "manga"
    out_dir = tmp_path / "out"
    p1 = _make_png(book_dir / "01.png", size=(300, 400), color=(240, 240, 240))
    p2 = _make_png(book_dir / "02.png", size=(300, 400), color=(240, 240, 240))
    for p, txt in ((p1, "第一页"), (p2, "第二页")):
        _make_png(Path(get_inpainted_path(str(p), create_dir=True)), size=(300, 400), color=(255, 255, 255))
        _write_page_json(p, [_make_region(translation=txt, font_size=26, direction="h")])

    service = AgentPageService(allowed_roots=[str(tmp_path)])

    async def _run():
        # Concurrent async calls on same loop
        r1, r2 = await asyncio.gather(
            service.rerender_page_async(str(p1), output_dir=str(out_dir)),
            service.rerender_page_async(str(p2), output_dir=str(out_dir)),
        )
        assert os.path.isfile(r1["output_path"])
        assert os.path.isfile(r2["output_path"])
        # Sync wrapper invoked from inside running event loop twice (reuses single persistent worker)
        s1 = service.rerender_page(str(p1), output_dir=str(out_dir))
        s2 = service.rerender_page(str(p2), output_dir=str(out_dir))
        assert os.path.isfile(s1["output_path"])
        assert os.path.isfile(s2["output_path"])

    asyncio.run(_run())


def test_p1_1_stale_editor_base_ignored_and_p1_2_rgba_overlays_preserved(tmp_path: Path):
    from manga_translator.utils.path_manager import get_work_image_path

    book_dir = tmp_path / "manga"
    out_dir = tmp_path / "out"

    # RGBA page with fully transparent top-left margin (alpha=0)
    p1 = book_dir / "rgba_page.png"
    p1.parent.mkdir(parents=True, exist_ok=True)
    rgba_base = np.zeros((300, 300, 4), dtype=np.uint8)
    rgba_base[100:250, 50:250] = (245, 245, 245, 255)
    Image.fromarray(rgba_base, mode="RGBA").save(p1, format="PNG")

    # Create a STALE 2x editor_base without upscale_ratio/colorizer in JSON
    stale_work = Path(get_work_image_path(str(p1), create_dir=True))
    _make_png(stale_work, size=(600, 600), color=(120, 120, 120))

    # Paint a vivid green overlay in the transparent margin (10..40, 10..40)
    paint_b64 = _make_b64_rgba_overlay(300, 300, rect=(10, 10, 40, 40), rgba=(0, 220, 0, 255))
    _write_page_json(
        p1,
        [_make_region(x1=80, y1=120, x2=220, y2=200, translation="透明图测试", direction="h")],
        extra_page_fields={
            "original_width": 300,
            "original_height": 300,
            "mask_raw": _make_b64_mask(300, 300, rect=(80, 120, 220, 200)),
            "paint_overlay": paint_b64,
        },
    )

    service = AgentPageService(allowed_roots=[str(tmp_path)])

    # P1-1: stale 600x600 editor_base MUST be ignored -> image_size stays [300, 300]
    insp = service.inspect_page(str(p1), draw_overlay=True)
    assert insp["image_size"] == [300, 300]
    assert insp["work_image_path"] is None

    # P2-5: overlay on RGBA transparent margin composites onto white (not black)
    with Image.open(insp["overlay_path"]) as ov:
        ov_arr = np.asarray(ov.convert("RGB"))
    assert int(ov_arr[5, 5].mean()) > 240

    # P1-2 & P1-5: rerender preserves green overlay over transparent region AND updates translation_map + last_export_dir
    res = service.rerender_page(str(p1), output_dir=str(out_dir))
    assert res["image_size"] == [300, 300]
    assert "warning" in res  # no inpainted base image

    with Image.open(res["output_path"]) as rendered:
        assert rendered.mode == "RGBA"
        out_rgba = np.asarray(rendered)
    # Green paint overlay inside transparent margin must be visible with alpha=255
    assert out_rgba[20, 20, 1] > 200 and out_rgba[20, 20, 3] == 255
    # Untouched transparent corner stays transparent
    assert out_rgba[2, 2, 3] == 0

    # P1-5: translation_map.json and last_export_dir now let list_pages(out_dir) & inspect_page(p1) find it automatically
    assert (out_dir / "translation_map.json").is_file()
    out_listed = service.list_pages(str(out_dir))
    assert out_listed["pages"][0]["status"] == "translated"
    assert Path(out_listed["pages"][0]["source_path"]) == p1
    insp_after = service.inspect_page(str(p1), draw_overlay=False)
    assert Path(insp_after["rendered_path"]) == Path(res["output_path"])


def test_p1_4_p1_7_p1_8_p2_4_validation_parity_and_legacy_json(tmp_path: Path):
    book_dir = tmp_path / "manga"
    out_dir = tmp_path / "out"
    p_new = _make_png(book_dir / "new.png", size=(300, 400))

    service = AgentPageService(allowed_roots=[str(tmp_path)])

    # P2-4: failed add on unprocessed page must NOT leave orphan manga_translator_work/json dir
    with pytest.raises(ValueError, match="Unknown field"):
        service.edit_regions(str(p_new), operations=[{"add": {"bbox": [10, 10, 80, 80], "fontSize": 24}}])
    assert not (book_dir / "manga_translator_work").exists()

    # Initializing new JSON with translated add sets detect_only=False and includes white frame
    init_res = service.edit_regions(
        str(p_new),
        operations=[{"add": {"bbox": [40, 40, 220, 160], "translation": "新框译文", "bg_color": "#ffffff"}}],
    )
    assert init_res["changed"] is True
    new_doc = json.loads(Path(init_res["json_path"]).read_text(encoding="utf-8"))
    new_page = next(iter(new_doc.values()))
    assert new_page["detect_only"] is False
    assert new_page["regions"][0]["has_custom_white_frame"] is True

    # P1-7 & null source_text safety: null source_text does NOT wipe existing OCR text
    service.edit_regions(str(p_new), operations=[{"region_id": 0, "source_text": "保留原文"}])
    res_null = service.edit_regions(str(p_new), operations=[{"region_id": 0, "source_text": None}])
    assert res_null["changed"] is False
    assert service.inspect_page(str(p_new), draw_overlay=False)["regions"][0]["source_text"] == "保留原文"

    for bad_op in (
        {"region_id": 0, "font_size": 0.2},
        {"region_id": 0, "font_size": float("inf")},
        {"region_id": 0, "stroke_width": float("nan")},
        {"region_id": 0, "angle": float("inf")},
        {"region_id": 0, "fontSize": 20},
    ):
        with pytest.raises(ValueError):
            service.edit_regions(str(p_new), operations=[bad_op])

    # P1-4 & P1-8: legacy list-only JSON + hex bg_color + empty texts + null stroke_width + font_color priority
    p_legacy = _make_png(book_dir / "legacy.png", size=(320, 420), color=(255, 255, 255))
    legacy_json = Path(get_json_path(str(p_legacy), create_dir=True))
    legacy_region = _make_region(
        x1=40,
        y1=60,
        x2=240,
        y2=180,
        translation="兼容测试",
        direction="h",
        fg_colors=[0, 0, 255],
        bg_colors=None,
        extra={
            "font_color": "#ff0000",  # must beat stale fg_colors=[0, 0, 255]
            "bg_color": "#ffffff",
            "bg_colors": None,
            "texts": [],
            "stroke_width": None,
        },
    )
    legacy_json.write_text(
        json.dumps({"C:/old_machine/legacy.png": [legacy_region]}, ensure_ascii=False),
        encoding="utf-8",
    )

    # Config with null save_quality, legacy direction="hr", and semantic_linebreak=True
    quirky_cfg = tmp_path / "quirky.json"
    quirky_cfg.write_text(
        json.dumps(
            {
                "render": {"direction": "hr", "semantic_linebreak": True},
                "cli": {"save_quality": None},
            }
        ),
        encoding="utf-8",
    )
    rr = service.rerender_page(str(p_legacy), output_dir=str(out_dir), config_path=str(quirky_cfg))
    assert rr["rendered_regions"] == 1
    assert rr["skipped_regions"] == 0
    with Image.open(rr["output_path"]) as img_out:
        arr = np.asarray(img_out.convert("RGB"))
    # Red font_color (#ff0000) won over stale blue fg_colors -> red channel strongly dominates blue on glyphs
    red_pixels = (arr[:, :, 0] > 180) & (arr[:, :, 2] < 80)
    assert int(red_pixels.sum()) > 20


def test_p1_6_p2_2_mcp_strict_jsonrpc_logging_bom_and_string_booleans(tmp_path: Path):
    import logging

    book_dir = tmp_path / "manga"
    p1 = _make_png(book_dir / "01.png")
    _write_page_json(p1, [_make_region(translation="协议测试")])

    service = AgentPageService(allowed_roots=[str(tmp_path)])
    server = MangaTranslatorMcpServer(service)

    # initialize advertises logging capability
    init_resp = server.handle_message(
        {"jsonrpc": "2.0", "id": 0, "method": "initialize", "params": {"protocolVersion": "2025-11-25"}}
    )
    assert init_resp["id"] == 0
    assert "logging" in init_resp["result"]["capabilities"]

    # Empty string id is valid
    assert server.handle_message({"jsonrpc": "2.0", "id": "", "method": "ping"})["id"] == ""

    # Invalid ids and malformed objects without id MUST return -32600 (not None)
    for bad_msg in (
        {},
        {"jsonrpc": "1.0", "method": "ping"},
        {"jsonrpc": "2.0", "id": None, "method": "ping"},
        {"jsonrpc": "2.0", "id": True, "method": "ping"},
        {"jsonrpc": "2.0", "id": {"bad": 1}, "method": "ping"},
    ):
        resp = server.handle_message(bad_msg)
        assert resp is not None and resp["error"]["code"] == -32600, bad_msg

    # logging/setLevel updates manga-translator logger and rejects invalid levels
    ok_log = server.handle_message(
        {"jsonrpc": "2.0", "id": 10, "method": "logging/setLevel", "params": {"level": "debug"}}
    )
    assert ok_log["result"] == {}
    assert logging.getLogger("manga-translator").level == logging.DEBUG
    bad_log = server.handle_message(
        {"jsonrpc": "2.0", "id": 11, "method": "logging/setLevel", "params": {"level": "verbose"}}
    )
    assert bad_log["error"]["code"] == ERR_INVALID_PARAMS

    # String boolean "false" must actually mean False (not truthy!)
    call_resp = server.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 12,
            "method": "tools/call",
            "params": {
                "name": "inspect_page",
                "arguments": {"image_path": str(p1), "draw_overlay": "false"},
            },
        }
    )
    assert call_resp["result"]["isError"] is False
    parsed = json.loads(call_resp["result"]["content"][0]["text"])
    assert parsed["overlay_path"] is None

    # Overflow/non-finite numeric error returned as tool isError=True (not -32603)
    inf_resp = server.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 13,
            "method": "tools/call",
            "params": {
                "name": "edit_regions",
                "arguments": {"image_path": str(p1), "operations": [{"region_id": 0, "font_size": float("inf")}]},
            },
        }
    )
    assert inf_resp["result"]["isError"] is True

    # UTF-8 BOM prefixed frame parses cleanly
    bom_payload = b"\xef\xbb\xbf" + json.dumps({"jsonrpc": "2.0", "id": 14, "method": "ping"}).encode("utf-8") + b"\n"
    out_buf = io.BytesIO()
    server.serve_streams(io.BytesIO(bom_payload), out_buf)
    bom_resp = json.loads(out_buf.getvalue().decode("utf-8"))
    assert bom_resp["id"] == 14 and bom_resp["result"] == {}
