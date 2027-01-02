from PyQt6.QtCore import QTimer
from qfluentwidgets import CaptionLabel, ComboBox, isDarkTheme, themeColor

from manga_translator.workflow_stages import (
    WORKFLOW_CATEGORY_SPECS,
    WorkflowCategory,
    WorkflowMode,
    WorkflowSpec,
    apply_workflow_mode_to_cli,
    get_category_workflow_specs,
    get_workflow_category_spec,
    get_workflow_spec,
    resolve_workflow_mode,
)

def _set_progress_state(self, state: str):
    return


def _set_start_button_state(self, state: str):
    return


def _get_last_mode_by_category(self) -> dict[WorkflowCategory, WorkflowMode]:
    cache = getattr(self, "_last_workflow_mode_by_category", None)
    if not isinstance(cache, dict):
        cache = {
            cat_spec.category: cat_spec.default_mode
            for cat_spec in WORKFLOW_CATEGORY_SPECS
        }
        self._last_workflow_mode_by_category = cache
    return cache


def _read_local_json_export(self) -> bool:
    try:
        return bool(self.config_service.get_config().cli.export_from_local_json)
    except Exception:
        return False


def _combo_add_workflow_item(combo, text: str, mode: WorkflowMode) -> None:
    if isinstance(combo, ComboBox):
        combo.addItem(text, userData=mode)
    else:
        combo.addItem(text, mode)


def _resolve_workflow_spec_for_ui(
    self,
    index_or_spec: int | WorkflowMode | WorkflowSpec | None = None,
) -> WorkflowSpec:
    if isinstance(index_or_spec, WorkflowSpec):
        return index_or_spec
    if isinstance(index_or_spec, WorkflowMode):
        return get_workflow_spec(index_or_spec)

    combo = getattr(self, "workflow_mode_combo", None)
    if index_or_spec is None:
        if combo is not None:
            idx = combo.currentIndex()
            data = combo.itemData(idx) if idx >= 0 and hasattr(combo, "itemData") else None
            if isinstance(data, WorkflowMode):
                return get_workflow_spec(data)
            if idx >= 0:
                return get_workflow_spec(idx)
        try:
            return get_workflow_spec(resolve_workflow_mode(self.config_service.get_config()))
        except Exception:
            return get_workflow_spec(WorkflowMode.NORMAL)

    idx = int(index_or_spec)
    if combo is not None and 0 <= idx < combo.count() and hasattr(combo, "itemData"):
        data = combo.itemData(idx)
        if isinstance(data, WorkflowMode):
            return get_workflow_spec(data)
    return get_workflow_spec(idx)


def _build_workflow_pill_styles() -> tuple[str, str, str, str, str, str, str, str]:
    accent = themeColor()
    r, g, b = accent.red(), accent.green(), accent.blue()
    dark = isDarkTheme()

    if dark:
        active_text = accent.lighter(150).name()
        active_step = (
            f"QLabel {{ padding: 2px 9px; border-radius: 10px; font-size: 12px; font-weight: 600; "
            f"color: {active_text}; background-color: rgba({r}, {g}, {b}, 0.25); "
            f"border: 1px solid rgba({r}, {g}, {b}, 0.48); }}"
        )
        skipped_step = (
            "QLabel { padding: 2px 9px; border-radius: 10px; font-size: 12px; "
            "color: rgba(210, 210, 210, 0.50); background-color: rgba(255, 255, 255, 0.05); "
            "border: 1px solid rgba(255, 255, 255, 0.11); text-decoration: line-through; }"
        )
        badge_neutral = (
            "QLabel { padding: 1px 7px; border-radius: 4px; font-size: 11px; font-weight: 500; "
            "color: rgba(235, 235, 235, 0.88); background-color: rgba(255, 255, 255, 0.08); "
            "border: 1px solid rgba(255, 255, 255, 0.16); }"
        )
        badge_accent = (
            f"QLabel {{ padding: 1px 7px; border-radius: 4px; font-size: 11px; font-weight: 600; "
            f"color: {active_text}; background-color: rgba({r}, {g}, {b}, 0.18); "
            f"border: 1px solid rgba({r}, {g}, {b}, 0.40); }}"
        )
        arrow_style = "QLabel { color: rgba(210, 210, 210, 0.50); font-size: 12px; padding: 0 1px; }"
        sep_style = "QLabel { color: rgba(210, 210, 210, 0.28); font-size: 12px; padding: 0 2px; }"
        strip_style = (
            "QWidget#workflow_info_strip { "
            "background-color: transparent; "
            "border: none; "
            "border-bottom: 1px solid rgba(255, 255, 255, 0.09); }"
        )
        subtitle_style = "QLabel { color: rgba(225, 225, 225, 0.78); font-size: 12px; }"
    else:
        active_text = accent.darker(135).name()
        active_step = (
            f"QLabel {{ padding: 2px 9px; border-radius: 10px; font-size: 12px; font-weight: 600; "
            f"color: {active_text}; background-color: rgba({r}, {g}, {b}, 0.14); "
            f"border: 1px solid rgba({r}, {g}, {b}, 0.34); }}"
        )
        skipped_step = (
            "QLabel { padding: 2px 9px; border-radius: 10px; font-size: 12px; "
            "color: rgba(95, 95, 95, 0.66); background-color: rgba(0, 0, 0, 0.035); "
            "border: 1px solid rgba(0, 0, 0, 0.09); text-decoration: line-through; }"
        )
        badge_neutral = (
            "QLabel { padding: 1px 7px; border-radius: 4px; font-size: 11px; font-weight: 500; "
            "color: rgba(55, 55, 55, 0.88); background-color: rgba(0, 0, 0, 0.045); "
            "border: 1px solid rgba(0, 0, 0, 0.11); }"
        )
        badge_accent = (
            f"QLabel {{ padding: 1px 7px; border-radius: 4px; font-size: 11px; font-weight: 600; "
            f"color: {active_text}; background-color: rgba({r}, {g}, {b}, 0.10); "
            f"border: 1px solid rgba({r}, {g}, {b}, 0.30); }}"
        )
        arrow_style = "QLabel { color: rgba(85, 85, 85, 0.60); font-size: 12px; padding: 0 1px; }"
        sep_style = "QLabel { color: rgba(0, 0, 0, 0.20); font-size: 12px; padding: 0 2px; }"
        strip_style = (
            "QWidget#workflow_info_strip { "
            "background-color: transparent; "
            "border: none; "
            "border-bottom: 1px solid rgba(0, 0, 0, 0.07); }"
        )
        subtitle_style = "QLabel { color: rgba(55, 55, 55, 0.82); font-size: 12px; }"

    return (
        active_step,
        skipped_step,
        badge_neutral,
        badge_accent,
        arrow_style,
        sep_style,
        strip_style,
        subtitle_style,
    )


def _sync_local_json_checkbox(self, spec: WorkflowSpec, local_json_export: bool) -> None:
    checkbox = getattr(self, "workflow_local_json_checkbox", None)
    if checkbox is None:
        return
    checkbox.setVisible(bool(spec.supports_local_json_export))
    checkbox.blockSignals(True)
    try:
        checkbox.setChecked(bool(local_json_export))
    finally:
        checkbox.blockSignals(False)


def _rebuild_workflow_stage_bar(self, spec: WorkflowSpec, local_json_export: bool) -> None:
    stage_layout = getattr(self, "workflow_stage_layout", None)
    badge_label = getattr(self, "workflow_badge_label", None)
    badge_sep = getattr(self, "workflow_badge_sep", None)
    info_strip = getattr(self, "workflow_info_strip", None)
    subtitle_label = getattr(self, "translation_page_subtitle", None)
    if stage_layout is None and badge_label is None and info_strip is None:
        return

    (
        active_style,
        skipped_style,
        badge_neutral,
        badge_accent,
        arrow_style,
        sep_style,
        strip_style,
        subtitle_style,
    ) = _build_workflow_pill_styles()

    if info_strip is not None:
        info_strip.setStyleSheet(strip_style)
    if subtitle_label is not None and info_strip is not None:
        subtitle_label.setStyleSheet(subtitle_style)

    steps = spec.resolve_display_steps(export_from_local_json=local_json_export)
    badge_key = spec.resolve_badge_key(export_from_local_json=local_json_export)

    if badge_label is not None:
        if badge_key:
            badge_label.setText(self._t(badge_key))
            badge_label.setStyleSheet(
                badge_accent if (local_json_export and spec.supports_local_json_export) else badge_neutral
            )
            badge_label.setVisible(True)
        else:
            badge_label.setText("")
            badge_label.setVisible(False)

    if badge_sep is not None:
        badge_sep.setStyleSheet(sep_style)
        badge_sep.setVisible(bool(badge_key and steps))

    if stage_layout is not None:
        while stage_layout.count():
            item = stage_layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.setParent(None)
                widget.deleteLater()

        for idx, step in enumerate(steps):
            pill = CaptionLabel(self._t(step.label_key))
            pill.setStyleSheet(active_style if step.active else skipped_style)
            stage_layout.addWidget(pill)
            if idx < len(steps) - 1:
                arrow = CaptionLabel("›")
                arrow.setStyleSheet(arrow_style)
                stage_layout.addWidget(arrow)


def _populate_category_combo(self, category: WorkflowCategory, selected_mode: WorkflowMode) -> None:
    combo = getattr(self, "workflow_mode_combo", None)
    if combo is None:
        return
    category_specs = get_category_workflow_specs(category)
    target_idx = 0
    combo.blockSignals(True)
    try:
        combo.clear()
        for idx, item_spec in enumerate(category_specs):
            _combo_add_workflow_item(combo, self._t(item_spec.label_key), item_spec.mode)
            if item_spec.mode is selected_mode:
                target_idx = idx
        if combo.count() > 0:
            combo.setCurrentIndex(target_idx)
    finally:
        combo.blockSignals(False)


def update_workflow_mode_description(
    self,
    index: int | WorkflowMode | WorkflowSpec | None = None,
):
    """根据翻译流程模式更新翻译任务卡内的模式标题、徽章、步骤条与提示文字。"""
    if not hasattr(self, "translation_page_subtitle"):
        return

    spec = _resolve_workflow_spec_for_ui(self, index)
    local_json_export = _read_local_json_export(self)
    tip_key = spec.resolve_tip_key(export_from_local_json=local_json_export)
    tip_text = self._t(tip_key)

    if hasattr(self, "translation_page_title"):
        self.translation_page_title.setText(self._t(spec.label_key))
    self.translation_page_subtitle.setText(tip_text)
    self.translation_page_subtitle.setToolTip(tip_text)
    _rebuild_workflow_stage_bar(self, spec, local_json_export)
    _sync_local_json_checkbox(self, spec, local_json_export)







def update_progress(self, current: int, total: int, message: str = ""):
    """更新进度条。"""
    progress_state = (int(current), int(total), str(message or ""))
    if getattr(self, "_last_progress_state", None) == progress_state:
        return
    self._last_progress_state = progress_state

    if total > 0:
        self.progress_bar.setMaximum(total)
        self.progress_bar.setValue(current)
        percentage = int((current / total) * 100) if total > 0 else 0
        self.progress_count_label.setText(f"{current}/{total} ({percentage}%)")
        if hasattr(self, "progress_info_label"):
            self.progress_info_label.setText(message or f"已完成 {current}/{total}")

        if not getattr(self, "_progress_active", False):
            self._progress_active = True
            _set_progress_state(self, "active")
    else:
        self._progress_active = False
        self.progress_bar.setMaximum(100)
        self.progress_bar.setValue(0)
        self.progress_count_label.setText("0/0 (0%)")
        if hasattr(self, "progress_info_label"):
            self.progress_info_label.setText("")
        _set_progress_state(self, "idle")


def reset_progress(self):
    """重置进度条为初始状态（灰色）。"""
    self._last_progress_state = None
    self._progress_active = False
    self.progress_bar.setMaximum(100)
    self.progress_bar.setValue(0)
    self.progress_count_label.setText("0/0 (0%)")
    if hasattr(self, "progress_info_label"):
        self.progress_info_label.setText("")
    _set_progress_state(self, "idle")


def on_translation_state_changed(self, is_translating: bool):
    """根据翻译状态更新开始/停止按钮。"""
    # 文件列表保持可选择，以便翻译期间仍可从主页进入编辑器；文件增删
    # 控件和业务层修改入口继续锁定，避免改变当前任务的输入。
    for name in (
        "add_files_button",
        "add_folder_button",
        "clear_list_button",
        "workflow_category_segment",
        "workflow_mode_combo",
        "workflow_local_json_checkbox",
        "env_page",
    ):
        widget = getattr(self, name, None)
        if widget is not None:
            widget.setEnabled(not is_translating)

    file_list = getattr(self, "file_list", None)
    if file_list is not None and hasattr(file_list, "set_remove_enabled"):
        file_list.set_remove_enabled(not is_translating)

    if is_translating:
        self.start_button.setEnabled(False)
        self.start_button.setText(self._t("Starting..."))
        QTimer.singleShot(2000, self._enable_stop_button)
    else:
        self.start_button.setEnabled(True)
        _set_start_button_state(self, "ready")

        try:
            self.start_button.clicked.disconnect()
        except TypeError:
            pass
        self.start_button.clicked.connect(self.controller.start_backend_task)
        self.update_start_button_text()


def enable_stop_button(self):
    """启用停止按钮（延迟调用）。"""
    if (
        self.controller.state_manager.is_translating()
        and not getattr(self.controller, "_stop_requested", False)
    ):
        self.start_button.setEnabled(True)
        self.start_button.setText(self._t("Stop Translation"))
        _set_start_button_state(self, "stop")
        try:
            self.start_button.clicked.disconnect()
        except TypeError:
            pass
        self.start_button.clicked.connect(self.controller.stop_task)


def set_stopping_state(self):
    """设置按钮为“停止中...”状态，避免重复点击。"""
    self.start_button.setEnabled(False)
    self.start_button.setText(self._t("Stopping..."))
    _set_start_button_state(self, "stopping")
    try:
        self.start_button.clicked.disconnect()
    except TypeError:
        pass


def _apply_selected_workflow_spec(self, spec: WorkflowSpec) -> None:
    _get_last_mode_by_category(self)[spec.category] = spec.mode
    config = self.config_service.get_config()
    apply_workflow_mode_to_cli(config, spec.mode)

    self.config_service.set_config(config)
    self.config_service.save_config_file()
    self.update_start_button_text()
    update_workflow_mode_description(self, spec)


def sync_workflow_mode_from_config(self):
    """从配置同步大类分段、子模式下拉框和导出附属开关。"""
    try:
        config = self.config_service.get_config()
        spec = get_workflow_spec(resolve_workflow_mode(config))
        _get_last_mode_by_category(self)[spec.category] = spec.mode

        prev_syncing = getattr(self, "_syncing_workflow_ui", False)
        self._syncing_workflow_ui = True
        try:
            segment = getattr(self, "workflow_category_segment", None)
            if segment is not None:
                segment.blockSignals(True)
                try:
                    segment.setCurrentItem(spec.category.value)
                    if not segment.isVisible():
                        slide_ani = getattr(segment, "slideAni", None)
                        if slide_ani is not None:
                            slide_ani.stop()
                        adjust_fn = getattr(segment, "_adjustIndicatorPos", None)
                        if callable(adjust_fn):
                            adjust_fn()
                finally:
                    segment.blockSignals(False)
                _populate_category_combo(self, spec.category, spec.mode)
            elif hasattr(self, "workflow_mode_combo"):
                self.workflow_mode_combo.blockSignals(True)
                try:
                    self.workflow_mode_combo.setCurrentIndex(spec.ui_index)
                finally:
                    self.workflow_mode_combo.blockSignals(False)
        finally:
            self._syncing_workflow_ui = prev_syncing

        update_workflow_mode_description(self, spec)
    except Exception as e:
        print(f"Error syncing workflow mode: {e}")


def on_workflow_category_changed(self, route_key: str):
    """处理翻译流程大类切换，并恢复该大类上次使用的子模式。"""
    if getattr(self, "_syncing_workflow_ui", False):
        return

    cat_spec = get_workflow_category_spec(route_key)
    last_modes = _get_last_mode_by_category(self)
    target_mode = last_modes.get(cat_spec.category, cat_spec.default_mode)
    if target_mode not in cat_spec.modes:
        target_mode = cat_spec.default_mode
    spec = get_workflow_spec(target_mode)

    prev_syncing = getattr(self, "_syncing_workflow_ui", False)
    self._syncing_workflow_ui = True
    try:
        _populate_category_combo(self, cat_spec.category, spec.mode)
    finally:
        self._syncing_workflow_ui = prev_syncing

    _apply_selected_workflow_spec(self, spec)


def on_workflow_mode_changed(self, index: int):
    """处理翻译流程模式改变并持久化。"""
    if getattr(self, "_syncing_workflow_ui", False) or index < 0:
        return
    spec = _resolve_workflow_spec_for_ui(self, index)
    _apply_selected_workflow_spec(self, spec)


def on_workflow_local_json_toggled(self, checked: bool):
    """处理导出模式行内「仅从本地 JSON 导出」开关并同步到设置页。"""
    if getattr(self, "_syncing_workflow_ui", False):
        return

    checked_bool = bool(checked)
    config = self.config_service.get_config()
    config.cli.export_from_local_json = checked_bool
    self.config_service.set_config(config)
    self.config_service.save_config_file()

    bindings = getattr(self, "_settings_value_bindings", None) or {}
    binding = bindings.get("cli.export_from_local_json")
    if binding is not None:
        setting_widget = binding[0]
        if hasattr(setting_widget, "setChecked"):
            try:
                setting_widget.blockSignals(True)
                try:
                    setting_widget.setChecked(checked_bool)
                finally:
                    setting_widget.blockSignals(False)
            except RuntimeError:
                pass
    self._settings_rendered_signature = None

    update_workflow_mode_description(self)


def update_start_button_text(self):
    """根据当前模式更新开始按钮文案。"""
    if self.controller.state_manager.is_translating():
        return

    try:
        config = self.config_service.get_config()
        spec = get_workflow_spec(resolve_workflow_mode(config))
        self.start_button.setText(self._t(spec.start_button_key))
    except Exception as e:
        self.start_button.setText(self._t("Start Translation"))
        print(f"Could not update button text: {e}")
