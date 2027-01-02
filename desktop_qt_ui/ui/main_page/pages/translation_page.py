from PyQt6.QtCore import Qt
from PyQt6.QtGui import QKeySequence
from PyQt6.QtWidgets import (
    QApplication,
    QGridLayout,
    QHBoxLayout,
    QLineEdit,
    QPlainTextEdit,
    QSizePolicy,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)
from qfluentwidgets import (
    BodyLabel,
    CaptionLabel,
    CardWidget,
    CheckBox,
    LineEdit,
    PrimaryPushButton,
    PushButton,
    SegmentedWidget,
    FluentIcon as FIF,
)

from manga_translator.workflow_stages import (
    WORKFLOW_CATEGORY_SPECS,
    WorkflowCategory,
    get_category_workflow_specs,
)
from ui.widgets.file_workspace import FileWorkspace
from ui.widgets.wheel_filter import NoWheelComboBox


class _TranslationPage(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self._paste_handler = None

    def set_paste_handler(self, handler) -> None:
        self._paste_handler = handler

    def keyPressEvent(self, event):
        focused = QApplication.focusWidget()
        if (
            self._paste_handler is not None
            and event.matches(QKeySequence.StandardKey.Paste)
            and not isinstance(focused, (QLineEdit, QTextEdit, QPlainTextEdit))
            and self._paste_handler()
        ):
            event.accept()
            return
        super().keyPressEvent(event)


def create_translation_page(self) -> QWidget:
    page = _TranslationPage()
    page_layout = QVBoxLayout(page)
    page_layout.setContentsMargins(12, 10, 12, 8)
    page_layout.setSpacing(8)

    input_card = CardWidget()
    input_layout = QVBoxLayout(input_card)
    input_layout.setContentsMargins(10, 8, 10, 8)
    input_layout.setSpacing(6)

    file_toolbar = QHBoxLayout()
    file_toolbar.setContentsMargins(0, 0, 0, 0)
    file_toolbar.setSpacing(6)
    self.add_files_button = PushButton(self._t("Add Files"))
    self.add_folder_button = PushButton(self._t("Add Folder"))
    self.clear_list_button = PushButton(self._t("Clear List"))
    self.add_files_button.setIcon(FIF.ADD)
    self.add_folder_button.setIcon(FIF.FOLDER_ADD)
    self.clear_list_button.setIcon(FIF.BROOM)
    file_toolbar.addWidget(self.add_files_button)
    file_toolbar.addWidget(self.add_folder_button)
    file_toolbar.addWidget(self.clear_list_button)
    file_toolbar.addStretch(1)
    input_layout.addLayout(file_toolbar)

    self.file_workspace = FileWorkspace(
        data_service=getattr(self.controller, "file_list_data_service", None),
        translate=self._t,
    )
    self.file_list = self.file_workspace
    page.set_paste_handler(self.file_workspace.paste_paths_from_clipboard)
    input_layout.addWidget(self.file_workspace, 1)
    page_layout.addWidget(input_card, 1)

    task_card = CardWidget()
    task_layout = QGridLayout(task_card)
    task_layout.setContentsMargins(12, 10, 12, 10)
    task_layout.setHorizontalSpacing(8)
    task_layout.setVerticalSpacing(6)
    self.translation_task_title = BodyLabel(self._t("Translation Task"))
    self.translation_task_title.setStyleSheet("font-weight: 600;")
    task_layout.addWidget(self.translation_task_title, 0, 0, 1, 6)

    self.workflow_info_strip = QWidget()
    self.workflow_info_strip.setObjectName("workflow_info_strip")
    self.workflow_info_strip.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
    info_strip_layout = QVBoxLayout(self.workflow_info_strip)
    info_strip_layout.setContentsMargins(0, 2, 0, 8)
    info_strip_layout.setSpacing(4)

    info_top_row = QHBoxLayout()
    info_top_row.setContentsMargins(0, 0, 0, 0)
    info_top_row.setSpacing(6)
    self.translation_page_title = BodyLabel(self._t("Normal Translation"))
    self.translation_page_title.setStyleSheet("font-size: 14px; font-weight: 600;")
    self.workflow_badge_label = CaptionLabel("")
    self.workflow_badge_label.setVisible(False)
    self.workflow_badge_sep = CaptionLabel("|")
    self.workflow_badge_sep.setVisible(False)
    self.workflow_stage_bar = QWidget()
    self.workflow_stage_layout = QHBoxLayout(self.workflow_stage_bar)
    self.workflow_stage_layout.setContentsMargins(0, 0, 0, 0)
    self.workflow_stage_layout.setSpacing(4)
    info_top_row.addWidget(self.translation_page_title)
    info_top_row.addWidget(self.workflow_badge_label)
    info_top_row.addWidget(self.workflow_badge_sep)
    info_top_row.addWidget(self.workflow_stage_bar)
    info_top_row.addStretch(1)
    info_strip_layout.addLayout(info_top_row)

    self.translation_page_subtitle = CaptionLabel(
        self._t("Tip: Standard translation pipeline with detection, OCR, translation and rendering")
    )
    self.translation_page_subtitle.setWordWrap(True)
    self.translation_page_subtitle.setToolTip(self.translation_page_subtitle.text())
    info_strip_layout.addWidget(self.translation_page_subtitle)
    task_layout.addWidget(self.workflow_info_strip, 1, 0, 1, 6)

    self.output_folder_label = CaptionLabel(self._t("Output Directory:"))
    task_layout.addWidget(self.output_folder_label, 2, 0)
    self.output_folder_input = LineEdit()
    self.output_folder_input.setPlaceholderText(self._t("Select or drag output folder..."))
    task_layout.addWidget(self.output_folder_input, 2, 1, 1, 3)
    self.browse_button = PushButton(self._t("Browse..."))
    self.open_button = PushButton(self._t("Open"))
    task_layout.addWidget(self.browse_button, 2, 4)
    task_layout.addWidget(self.open_button, 2, 5)

    self.workflow_mode_label = CaptionLabel(self._t("Translation Workflow Mode:"))
    task_layout.addWidget(self.workflow_mode_label, 3, 0)

    workflow_controls = QWidget()
    workflow_controls_layout = QHBoxLayout(workflow_controls)
    workflow_controls_layout.setContentsMargins(0, 0, 0, 0)
    workflow_controls_layout.setSpacing(8)

    self.workflow_category_segment = SegmentedWidget()
    self.workflow_category_segment.setSizePolicy(
        QSizePolicy.Policy.Maximum,
        QSizePolicy.Policy.Fixed,
    )
    for cat_spec in WORKFLOW_CATEGORY_SPECS:
        self.workflow_category_segment.addItem(
            cat_spec.category.value,
            self._t(cat_spec.label_key),
        )
    self.workflow_category_segment.setCurrentItem(WorkflowCategory.TRANSLATION.value)

    self.workflow_mode_combo = NoWheelComboBox()
    self.workflow_mode_combo.setMinimumWidth(180)
    self.workflow_mode_combo.setSizePolicy(
        QSizePolicy.Policy.Preferred,
        QSizePolicy.Policy.Fixed,
    )
    for spec in get_category_workflow_specs(WorkflowCategory.TRANSLATION):
        self.workflow_mode_combo.addItem(self._t(spec.label_key), userData=spec.mode)

    self.workflow_local_json_checkbox = CheckBox(self._t("label_export_from_local_json"))
    self.workflow_local_json_checkbox.setToolTip(self._t("desc_cli_export_from_local_json"))
    self.workflow_local_json_checkbox.setVisible(False)

    workflow_controls_layout.addWidget(self.workflow_category_segment)
    workflow_controls_layout.addWidget(self.workflow_mode_combo)
    workflow_controls_layout.addWidget(self.workflow_local_json_checkbox)
    workflow_controls_layout.addStretch(1)
    task_layout.addWidget(workflow_controls, 3, 1, 1, 4)

    self.start_button = PrimaryPushButton(self._t("Start Translation"))
    self.start_button.setFixedHeight(36)
    task_layout.addWidget(self.start_button, 3, 5)
    page_layout.addWidget(task_card, 0)
    self.translation_task_card = task_card

    self.add_files_button.clicked.connect(self._trigger_add_files)
    self.add_folder_button.clicked.connect(self.controller.add_folder)
    self.clear_list_button.clicked.connect(self.file_workspace.clear_action)
    self.file_workspace.selected_remove_requested.connect(
        lambda paths: [self.controller.remove_file(path) for path in paths]
    )
    self.file_workspace.clear_requested.connect(self.controller.clear_file_list)
    self.file_workspace.selection_count_changed.connect(
        lambda count: self.clear_list_button.setText(
            self._t("Clear Selected") if count else self._t("Clear List")
        )
    )
    self.browse_button.clicked.connect(self.controller.select_output_folder)
    self.open_button.clicked.connect(self.controller.open_output_folder)
    self.start_button.clicked.connect(self.controller.start_backend_task)
    self.workflow_category_segment.currentItemChanged.connect(self._on_workflow_category_changed)
    self.workflow_mode_combo.currentIndexChanged.connect(self._on_workflow_mode_changed)
    self.workflow_local_json_checkbox.toggled.connect(self._on_workflow_local_json_toggled)
    if hasattr(self, "_update_workflow_mode_description"):
        self._update_workflow_mode_description()

    return page
