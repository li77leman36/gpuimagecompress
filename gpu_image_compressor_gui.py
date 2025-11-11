#!/usr/bin/env python3
"""
Basic GUI for bulk GPU-accelerated compression of PNG and JPEG images using NVIDIA nvImageCodec.

Dependencies:
    python3 -m pip install --user nvidia-nvimgcodec-cu12 PySide6

Usage:
    python3 tools/gpu_image_compressor_gui.py
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
import subprocess

from PySide6.QtCore import QObject, Qt, QThread, Signal, Slot
from PySide6.QtGui import QTextCursor
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QFileDialog,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QPlainTextEdit,
    QProgressBar,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from nvidia import nvimgcodec


SUPPORTED_SUFFIXES = {".png", ".jpg", ".jpeg"}


class CompressionWorker(QObject):
    """Worker object that performs GPU compression in a background thread."""

    progress_changed = Signal(int, int)  # processed, total
    status_message = Signal(str)
    completed = Signal()
    failed = Signal(str)

    def __init__(
        self,
        input_dir: Path,
        output_dir: Path,
        target_format: str,
        quality: int,
    ) -> None:
        super().__init__()
        self._input_dir = input_dir
        self._output_dir = output_dir
        self._target_format = target_format
        self._quality = quality
        self._should_stop = False

    @Slot()
    def run(self) -> None:
        try:
            decoder = nvimgcodec.Decoder()
            encoder = nvimgcodec.Encoder()
            encode_params = nvimgcodec.EncodeParams()

            if self._target_format == "jpeg":
                encode_params.quality_type = nvimgcodec.QualityType.DEFAULT
                encode_params.quality_value = float(self._quality)
                codec = "jpeg"
                target_suffix = ".jpg"
            else:
                codec = "png"
                target_suffix = ".png"

            files = sorted(
                path
                for path in self._input_dir.rglob("*")
                if path.is_file() and path.suffix.lower() in SUPPORTED_SUFFIXES
            )

            total = len(files)
            if total == 0:
                self.status_message.emit("No PNG or JPEG files were found in the input folder.")
                self.completed.emit()
                return

            self.status_message.emit(f"Found {total} image(s). Starting compression on the GPU...")

            for index, source_path in enumerate(files, start=1):
                if self._should_stop:
                    self.status_message.emit("Compression cancelled.")
                    break
                try:
                    with source_path.open("rb") as file_handle:
                        bytes_data = file_handle.read()

                    code_stream = nvimgcodec.CodeStream(bytes_data)
                    image = decoder.read(code_stream)

                    # Ensure the image data is GPU-resident for encode.
                    gpu_image = image.cuda()

                    relative_path = source_path.relative_to(self._input_dir)
                    destination_path = (self._output_dir / relative_path).with_suffix(target_suffix)
                    destination_path.parent.mkdir(parents=True, exist_ok=True)

                    encoder.write(str(destination_path), gpu_image, codec, encode_params)

                    self.status_message.emit(
                        f"[{index}/{total}] Compressed '{source_path.name}' → '{destination_path.name}'"
                    )
                except Exception as exc:  # noqa: BLE001
                    self.status_message.emit(f"Error compressing '{source_path}': {exc}")

                self.progress_changed.emit(index, total)

            self.completed.emit()
        except Exception as exc:  # noqa: BLE001
            self.failed.emit(str(exc))

    def request_stop(self) -> None:
        self._should_stop = True


class CompressorWindow(QWidget):
    """Main window for the GPU image compressor."""

    def __init__(self, default_input: Path | None = None, default_output: Path | None = None) -> None:
        super().__init__()
        self.setWindowTitle("GPU Image Compressor")
        self.resize(680, 520)

        self._thread: QThread | None = None
        self._worker: CompressionWorker | None = None

        # UI elements
        self.gpu_label = QLabel()
        self.gpu_label.setTextFormat(Qt.TextFormat.RichText)

        self.input_line_edit = QLineEdit()
        self.input_line_edit.setPlaceholderText("Select the folder containing PNG/JPEG files…")
        self.input_line_edit.setReadOnly(True)

        self.output_line_edit = QLineEdit()
        self.output_line_edit.setPlaceholderText("Select the output folder…")
        self.output_line_edit.setReadOnly(True)

        self.format_combo = QComboBox()
        self.format_combo.addItems(["JPEG", "PNG"])

        self.quality_slider = QSlider(Qt.Orientation.Horizontal)
        self.quality_slider.setRange(1, 100)
        self.quality_slider.setValue(85)
        self.quality_label = QLabel("85")

        self.start_button = QPushButton("Start Compression")
        self.cancel_button = QPushButton("Cancel")
        self.cancel_button.setEnabled(False)

        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)

        self.log_output = QPlainTextEdit()
        self.log_output.setReadOnly(True)

        # Layout setup
        layout = QVBoxLayout(self)
        layout.addWidget(self.gpu_label)
        layout.addLayout(self._build_path_selector("Input folder:", self.input_line_edit, self._choose_input_dir))
        layout.addLayout(self._build_path_selector("Output folder:", self.output_line_edit, self._choose_output_dir))
        layout.addWidget(self._build_settings_group())
        layout.addLayout(self._build_controls())
        layout.addWidget(self.progress_bar)
        layout.addWidget(self.log_output)

        self.format_combo.currentTextChanged.connect(self._toggle_quality_controls)
        self.quality_slider.valueChanged.connect(lambda value: self.quality_label.setText(str(value)))
        self.start_button.clicked.connect(self._start_compression)
        self.cancel_button.clicked.connect(self._cancel_compression)

        if default_input:
            self.input_line_edit.setText(str(default_input))
        if default_output:
            self.output_line_edit.setText(str(default_output))
        self._toggle_quality_controls(self.format_combo.currentText())
        self._refresh_gpu_status()

    def _build_path_selector(self, label_text: str, line_edit: QLineEdit, handler) -> QHBoxLayout:
        layout = QHBoxLayout()
        label = QLabel(label_text)
        browse_button = QPushButton("Browse…")
        browse_button.clicked.connect(handler)

        layout.addWidget(label)
        layout.addWidget(line_edit, stretch=1)
        layout.addWidget(browse_button)
        return layout

    def _build_settings_group(self) -> QGroupBox:
        group_box = QGroupBox("Encoding settings")
        grid = QGridLayout()

        grid.addWidget(QLabel("Output format:"), 0, 0)
        grid.addWidget(self.format_combo, 0, 1)

        grid.addWidget(QLabel("JPEG quality:"), 1, 0)
        quality_layout = QHBoxLayout()
        quality_layout.addWidget(self.quality_slider)
        quality_layout.addWidget(self.quality_label)
        grid.addLayout(quality_layout, 1, 1)

        group_box.setLayout(grid)
        return group_box

    def _build_controls(self) -> QHBoxLayout:
        controls = QHBoxLayout()
        controls.addWidget(self.start_button)
        controls.addWidget(self.cancel_button)
        controls.addStretch(1)
        return controls

    @Slot()
    def _choose_input_dir(self) -> None:
        directory = QFileDialog.getExistingDirectory(self, "Select input directory")
        if directory:
            self.input_line_edit.setText(directory)

    @Slot()
    def _choose_output_dir(self) -> None:
        directory = QFileDialog.getExistingDirectory(self, "Select output directory")
        if directory:
            self.output_line_edit.setText(directory)

    @Slot(str)
    def _toggle_quality_controls(self, format_name: str) -> None:
        is_jpeg = format_name.lower() == "jpeg"
        self.quality_slider.setEnabled(is_jpeg)
        self.quality_label.setEnabled(is_jpeg)

    @Slot()
    def _start_compression(self) -> None:
        if self._thread and self._thread.isRunning():
            QMessageBox.warning(self, "Compression running", "Please wait for the current job to finish.")
            return

        input_dir_text = self.input_line_edit.text().strip()
        output_dir_text = self.output_line_edit.text().strip()

        if not input_dir_text:
            QMessageBox.warning(self, "Missing input", "Select an input directory containing images.")
            return
        if not output_dir_text:
            QMessageBox.warning(self, "Missing output", "Select a destination directory.")
            return

        input_dir = Path(input_dir_text).expanduser()
        output_dir = Path(output_dir_text).expanduser()

        if not input_dir.exists() or not input_dir.is_dir():
            QMessageBox.critical(self, "Invalid input", "The input path does not exist or is not a directory.")
            return
        output_dir.mkdir(parents=True, exist_ok=True)

        target_format = self.format_combo.currentText().lower()
        quality = self.quality_slider.value()

        self.log_output.clear()
        self._append_log("Launching compression job…")

        self.progress_bar.setValue(0)
        self.start_button.setEnabled(False)
        self.cancel_button.setEnabled(True)

        self._worker = CompressionWorker(input_dir, output_dir, target_format, quality)
        self._thread = QThread()
        self._worker.moveToThread(self._thread)

        self._thread.started.connect(self._worker.run)
        self._worker.progress_changed.connect(self._update_progress)
        self._worker.status_message.connect(self._append_log)
        self._worker.completed.connect(self._on_worker_finished)
        self._worker.failed.connect(self._on_worker_failed)
        self._thread.finished.connect(self._thread.deleteLater)

        self._thread.start()

    @Slot()
    def _cancel_compression(self) -> None:
        if self._worker:
            self._worker.request_stop()
            self._append_log("Cancelling…")
        self.cancel_button.setEnabled(False)

    @Slot(int, int)
    def _update_progress(self, processed: int, total: int) -> None:
        if total <= 0:
            self.progress_bar.setValue(0)
            return
        percentage = int((processed / total) * 100)
        self.progress_bar.setValue(min(percentage, 100))

    @Slot(str)
    def _append_log(self, message: str) -> None:
        self.log_output.appendPlainText(message)
        cursor = self.log_output.textCursor()
        cursor.movePosition(QTextCursor.MoveOperation.End)
        self.log_output.setTextCursor(cursor)

    def _refresh_gpu_status(self) -> None:
        gpus = self._detect_gpus()
        if gpus:
            gpu_text = "<br>".join(gpus)
            self.gpu_label.setText(
                f"<span style='color:#2ecc71;font-weight:bold;'>GPU detected</span><br>{gpu_text}"
            )
        else:
            self.gpu_label.setText(
                "<span style='color:#e74c3c;font-weight:bold;'>No NVIDIA GPU detected</span>"
            )

    @staticmethod
    def _detect_gpus() -> list[str]:
        try:
            output = subprocess.check_output(["nvidia-smi", "-L"], text=True, timeout=5)
        except (FileNotFoundError, subprocess.CalledProcessError, subprocess.TimeoutExpired):
            return []
        gpus = [line.strip() for line in output.splitlines() if line.strip()]
        return gpus

    @Slot()
    def _on_worker_finished(self) -> None:
        self._append_log("Compression job finished.")
        self._cleanup_worker()

    @Slot(str)
    def _on_worker_failed(self, error_message: str) -> None:
        self._append_log(f"Job failed: {error_message}")
        QMessageBox.critical(self, "Compression failed", error_message)
        self._cleanup_worker()

    def _cleanup_worker(self) -> None:
        self.start_button.setEnabled(True)
        self.cancel_button.setEnabled(False)
        if self._worker:
            self._worker.deleteLater()
            self._worker = None
        if self._thread:
            self._thread.quit()
            self._thread.wait()
            self._thread = None


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="GPU-accelerated GUI for bulk image compression.")
    parser.add_argument("--input", type=Path, help="Optional starting input directory.")
    parser.add_argument("--output", type=Path, help="Optional starting output directory.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv or [])

    app = QApplication(sys.argv)
    window = CompressorWindow(args.input, args.output)
    window.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

