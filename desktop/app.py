from __future__ import annotations

import html
import json
import os
import shutil
import socket
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from PySide6.QtCore import QThread, QTimer, Qt, Signal, QUrl
from PySide6.QtGui import QCloseEvent
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QPushButton,
    QSizePolicy,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)
from PySide6.QtWebEngineWidgets import QWebEngineView


API_HOST = "127.0.0.1"
API_PORT = 8765
API_URL = f"http://{API_HOST}:{API_PORT}"


def project_root() -> Path:
    if getattr(sys, "frozen", False):
        return Path(getattr(sys, "_MEIPASS", Path(sys.executable).parent))
    return Path(__file__).resolve().parents[1]


PROJECT_ROOT = project_root()
BACKEND_PATH = PROJECT_ROOT / "backend"
WEB_ROOT = PROJECT_ROOT / "web"
WEB_URL = "http://127.0.0.1:3000"
if BACKEND_PATH.is_dir():
    sys.path.insert(0, str(BACKEND_PATH))


class ApiWorker(QThread):
    succeeded = Signal(str, object)
    failed = Signal(str, str)

    def __init__(self, action: str, payload: dict[str, Any] | None = None) -> None:
        super().__init__()
        self.action = action
        self.payload = payload or {}

    def run(self) -> None:
        path = {"health": "/api/health", "models": "/api/models", "chat": "/api/chat"}[self.action]
        data = json.dumps(self.payload).encode("utf-8") if self.action == "chat" else None
        request = Request(
            f"{API_URL}{path}",
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST" if data is not None else "GET",
        )
        try:
            with urlopen(request, timeout=185) as response:
                result = json.loads(response.read().decode("utf-8"))
            self.succeeded.emit(self.action, result)
        except HTTPError as error:
            try:
                detail = json.loads(error.read().decode("utf-8")).get("detail", str(error))
            except (json.JSONDecodeError, UnicodeDecodeError):
                detail = str(error)
            self.failed.emit(self.action, str(detail))
        except (URLError, TimeoutError, OSError, json.JSONDecodeError, UnicodeDecodeError) as error:
            self.failed.emit(self.action, f"ارتباط با سرویس محلی برقرار نشد: {error}")


class DoctorWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("DOCTOR AI")
        self.resize(1120, 760)
        self.setMinimumSize(780, 600)
        self.workers: list[ApiWorker] = []
        self.history: list[dict[str, str]] = []
        self.api_available = True
        self.use_web_frontend = (WEB_ROOT / "server.js").is_file()
        self.frontend_process: subprocess.Popen[bytes] | None = None
        self.frontend_wait_attempts = 0
        self.messages = QTextBrowser()
        self.model_picker = QComboBox()
        self.status = QLabel("در حال اتصال به سرویس محلی…")
        self._build_ui()
        self._start_api()
        if not self.use_web_frontend:
            QTimer.singleShot(650, self.refresh_status)

    def _build_web_ui(self) -> None:
        root = QWidget()
        root.setObjectName("root")
        root.setLayoutDirection(Qt.LayoutDirection.RightToLeft)
        layout = QVBoxLayout(root)
        layout.setContentsMargins(12, 10, 12, 10)
        layout.setSpacing(8)
        header = QHBoxLayout()
        brand = QLabel("DOCTOR AI")
        brand.setObjectName("brand")
        header.addWidget(brand)
        header.addStretch(1)
        self.connection_badge = QLabel("●  در حال راه‌اندازی رابط…")
        self.connection_badge.setObjectName("badge")
        header.addWidget(self.connection_badge)
        layout.addLayout(header)
        self.web_view = QWebEngineView()
        self.web_view.setUrl(QUrl("about:blank"))
        self.web_view.loadFinished.connect(self._on_frontend_loaded)
        layout.addWidget(self.web_view, 1)
        self.status.setObjectName("muted")
        layout.addWidget(self.status)
        self.setCentralWidget(root)

    def _build_ui(self) -> None:
        if self.use_web_frontend:
            self._build_web_ui()
            return
        root = QWidget()
        root.setObjectName("root")
        root.setLayoutDirection(Qt.LayoutDirection.RightToLeft)
        outer = QHBoxLayout(root)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        sidebar = QFrame()
        sidebar.setObjectName("sidebar")
        sidebar.setFixedWidth(245)
        side = QVBoxLayout(sidebar)
        side.setContentsMargins(18, 22, 18, 18)
        side.setSpacing(12)

        brand = QLabel("◉  DOCTOR AI")
        brand.setObjectName("brand")
        side.addWidget(brand)
        tagline = QLabel("دستیار هوشمند شخصی · روی همین دستگاه")
        tagline.setObjectName("muted")
        side.addWidget(tagline)
        side.addSpacing(22)
        side.addWidget(self._side_button("＋  گفت‌وگوی جدید", self.new_chat))
        for feature in ("⌘  ایجنت کدنویس", "◌  پژوهشگر", "▤  حافظه و تاریخچه"):
            button = self._side_button(f"{feature} · در نقشه‌راه")
            button.setEnabled(False)
            side.addWidget(button)
        side.addStretch(1)

        local_card = QFrame()
        local_card.setObjectName("card")
        local_layout = QVBoxLayout(local_card)
        local_layout.setContentsMargins(12, 12, 12, 12)
        local_layout.addWidget(QLabel("اتصال محلی"))
        local_layout.addWidget(QLabel("Ollama · 127.0.0.1:11434"))
        side.addWidget(local_card)
        side.addWidget(self._side_button("⚙  تنظیمات اتصال", self.refresh_status))
        outer.addWidget(sidebar)

        content = QWidget()
        content_layout = QVBoxLayout(content)
        content_layout.setContentsMargins(28, 22, 28, 22)
        content_layout.setSpacing(14)

        header = QHBoxLayout()
        title_block = QVBoxLayout()
        title = QLabel("سلام، سینا")
        title.setObjectName("pageTitle")
        title_block.addWidget(title)
        subtitle = QLabel("دستیار محلی تو؛ داده‌ها روی همین رایانه می‌مانند.")
        subtitle.setObjectName("muted")
        title_block.addWidget(subtitle)
        header.addLayout(title_block)
        header.addStretch(1)
        self.connection_badge = QLabel("●  بررسی اتصال…")
        self.connection_badge.setObjectName("badge")
        header.addWidget(self.connection_badge)
        content_layout.addLayout(header)

        self.messages.setObjectName("messages")
        self.messages.setOpenExternalLinks(False)
        self.messages.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.messages.setPlaceholderText("یک پیام بنویس تا گفت‌وگو را شروع کنیم.")
        content_layout.addWidget(self.messages, 1)

        controls = QHBoxLayout()
        controls.setSpacing(10)
        self.input = QLineEdit()
        self.input.setObjectName("messageInput")
        self.input.setPlaceholderText("پیام خود را بنویسید…")
        self.input.returnPressed.connect(self.send_message)
        controls.addWidget(self.input, 1)
        self.send_button = QPushButton("ارسال")
        self.send_button.setObjectName("sendButton")
        self.send_button.setEnabled(False)
        self.send_button.clicked.connect(self.send_message)
        controls.addWidget(self.send_button)
        content_layout.addLayout(controls)

        footer = QHBoxLayout()
        self.model_picker.setObjectName("modelPicker")
        self.model_picker.setEnabled(False)
        self.model_picker.setMinimumWidth(190)
        footer.addWidget(QLabel("مدل محلی"))
        footer.addWidget(self.model_picker)
        footer.addStretch(1)
        self.status.setObjectName("muted")
        footer.addWidget(self.status)
        content_layout.addLayout(footer)
        outer.addWidget(content, 1)
        self.setCentralWidget(root)

    @staticmethod
    def _side_button(text: str, callback: Any = None) -> QPushButton:
        button = QPushButton(text)
        button.setObjectName("sideButton")
        if callback:
            button.clicked.connect(callback)
        return button

    def _start_api(self) -> None:
        try:
            from doctor_ai.api import app
            import uvicorn
        except ImportError as error:
            self.status.setText(f"وابستگی بک‌اند نصب نیست: {error}")
            return

        if self._port_in_use():
            self.api_available = False
            self.connection_badge.setText("●  پورت محلی اشغال است")
            self.status.setText("برای امنیت، به سرویس ناشناس روی پورت 8765 وصل نمی‌شوم.")
            return

        config = uvicorn.Config(app, host=API_HOST, port=API_PORT, log_level="warning", access_log=False)
        self.server = uvicorn.Server(config)
        self.server_thread = threading.Thread(target=self.server.run, name="doctor-ai-api", daemon=True)
        self.server_thread.start()
        if self.use_web_frontend:
            self._start_frontend()

    def _start_frontend(self) -> None:
        node_path = Path(sys._MEIPASS) / "node" / "node.exe" if getattr(sys, "frozen", False) else Path(shutil.which("node") or "")
        server_entry = WEB_ROOT / "server.js"
        if not node_path.is_file() or not server_entry.is_file():
            self.status.setText("اجزای رابط وب دسکتاپ کامل نیستند؛ بستهٔ ویندوز را دوباره بسازید.")
            return
        if self._port_in_use(3000):
            self.status.setText("برای امنیت، به سرویس ناشناس روی پورت 3000 وصل نمی‌شوم.")
            return
        environment = os.environ.copy()
        environment.update({"PORT": "3000", "HOSTNAME": API_HOST, "DOCTOR_AI_LOCAL_API_URL": API_URL})
        try:
            self.frontend_process = subprocess.Popen(
                [str(node_path), str(server_entry)],
                cwd=str(WEB_ROOT),
                env=environment,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        except OSError as error:
            self.status.setText(f"رابط وب اجرا نشد: {error}")
            return
        self.frontend_wait_attempts = 0
        QTimer.singleShot(250, self._wait_for_frontend)

    def _wait_for_frontend(self) -> None:
        if self.frontend_process is None or self.frontend_process.poll() is not None:
            self.status.setText("راه‌اندازی رابط وب ناموفق بود؛ بستهٔ دسکتاپ را بررسی کنید.")
            return
        if self._port_in_use(3000):
            self.web_view.setUrl(QUrl(WEB_URL))
            self.status.setText("رابط DOCTOR AI از سرویس محلی اجرا می‌شود.")
            return
        self.frontend_wait_attempts += 1
        if self.frontend_wait_attempts >= 80:
            self.status.setText("رابط وب در زمان مجاز آماده نشد.")
            return
        QTimer.singleShot(250, self._wait_for_frontend)

    def _on_frontend_loaded(self, succeeded: bool) -> None:
        if succeeded:
            self.connection_badge.setText("●  رابط محلی آماده است")
            self.connection_badge.setProperty("connected", True)
        else:
            self.connection_badge.setText("●  رابط محلی در دسترس نیست")
            self.connection_badge.setProperty("connected", False)
        self.connection_badge.style().unpolish(self.connection_badge)
        self.connection_badge.style().polish(self.connection_badge)

    @staticmethod
    def _port_in_use(port: int = API_PORT) -> bool:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            return sock.connect_ex((API_HOST, port)) == 0


    def _request(self, action: str, payload: dict[str, Any] | None = None) -> None:
        if not self.api_available:
            return
        worker = ApiWorker(action, payload)
        self.workers.append(worker)
        worker.succeeded.connect(self._on_success)
        worker.failed.connect(self._on_failure)
        worker.finished.connect(lambda current=worker: self._remove_worker(current))
        worker.start()

    def _remove_worker(self, worker: ApiWorker) -> None:
        if worker in self.workers:
            self.workers.remove(worker)
        worker.deleteLater()

    def refresh_status(self) -> None:
        self._request("health")
        self._request("models")

    def _on_success(self, action: str, payload: dict[str, Any]) -> None:
        if action == "health":
            connected = payload.get("ollama") == "connected"
            self.connection_badge.setText("●  Ollama متصل است" if connected else "●  Ollama اجرا نیست")
            self.connection_badge.setProperty("connected", connected)
            self.connection_badge.style().unpolish(self.connection_badge)
            self.connection_badge.style().polish(self.connection_badge)
            self.status.setText("آماده · پردازش روی رایانه شما") if connected else self.status.setText("برای گفت‌وگو، Ollama را اجرا کنید.")
        elif action == "models":
            names = [item.get("name", "") for item in payload.get("models", []) if item.get("name")]
            previous = self.model_picker.currentText()
            self.model_picker.clear()
            self.model_picker.addItems(names)
            self.model_picker.setEnabled(bool(names))
            self.send_button.setEnabled(bool(names) and self.api_available)
            if previous in names:
                self.model_picker.setCurrentText(previous)
            if not names:
                self.status.setText("هیچ مدل نصب‌شده‌ای پیدا نشد؛ ابتدا یک مدل را در Ollama نصب کنید.")
        elif action == "chat":
            answer = str(payload.get("response", ""))
            self.history.append({"role": "assistant", "content": answer})
            self._append_message("DOCTOR AI", answer, "assistant")
            self.send_button.setEnabled(True)
            self.input.setEnabled(True)
            self.input.setFocus()
            self.status.setText("پاسخ از Ollama محلی دریافت شد.")

    def _on_failure(self, action: str, detail: str) -> None:
        if action in {"health", "models"}:
            if action == "health":
                self.connection_badge.setText("●  Ollama اجرا نیست")
                self.connection_badge.setProperty("connected", False)
                self.connection_badge.style().unpolish(self.connection_badge)
                self.connection_badge.style().polish(self.connection_badge)
                self.status.setText("Ollama را اجرا کنید و دوباره بررسی کنید.")
            elif action == "models":
                self.model_picker.clear()
                self.model_picker.setEnabled(False)
                self.send_button.setEnabled(False)
                self.status.setText(f"دریافت فهرست مدل‌ها انجام نشد: {detail}")
            return
        self._append_message("وضعیت اتصال", detail, "system")
        self.send_button.setEnabled(True)
        self.input.setEnabled(True)
        self.status.setText("ارسال انجام نشد؛ اتصال Ollama را بررسی کنید.")

    def send_message(self) -> None:
        text = self.input.text().strip()
        if not text or not self.send_button.isEnabled():
            return
        if not self.api_available:
            self._append_message("وضعیت اتصال", "پورت API توسط برنامه دیگری استفاده می‌شود؛ برای امنیت به آن وصل نمی‌شوم.", "system")
            return
        self._append_message("شما", text, "user")
        self.history.append({"role": "user", "content": text})
        self.input.clear()
        self.input.setEnabled(False)
        self.send_button.setEnabled(False)
        self.status.setText("در حال دریافت پاسخ از مدل محلی…")
        self._request("chat", {
            "model": self.model_picker.currentText().strip(),
            "message": text,
            "history": self.history[-20:-1],
        })

    def _append_message(self, speaker: str, text: str, kind: str) -> None:
        colors = {"assistant": "#9be6d1", "user": "#c4b6ff", "system": "#e5b97e"}
        safe_speaker = html.escape(speaker)
        safe_text = html.escape(text).replace("\n", "<br>")
        color = colors[kind]
        self.messages.append(
            f'<div style="margin:14px 4px;padding:14px 16px;border:1px solid #303946;'
            f'border-radius:12px;background:#1a2029;direction:rtl;text-align:right">'
            f'<b style="color:{color}">{safe_speaker}</b>'
            f'<div style="margin-top:8px;color:#d7dfe8;line-height:1.9">{safe_text}</div></div>'
        )
        self.messages.verticalScrollBar().setValue(self.messages.verticalScrollBar().maximum())

    def new_chat(self) -> None:
        self.history.clear()
        self.messages.clear()
        self.status.setText("گفت‌وگوی تازه آماده است.")

    def closeEvent(self, event: QCloseEvent) -> None:
        server = getattr(self, "server", None)
        if server:
            server.should_exit = True
        if self.frontend_process and self.frontend_process.poll() is None:
            self.frontend_process.terminate()
            try:
                self.frontend_process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self.frontend_process.kill()
                self.frontend_process.wait(timeout=3)
        for worker in self.workers:
            worker.requestInterruption()
            worker.wait(250)
        event.accept()


STYLESHEET = """
QMainWindow, QWidget#root { background: #11161e; color: #e8edf3; font-family: 'Segoe UI', 'Vazirmatn', sans-serif; font-size: 10pt; }
QFrame#sidebar { background: #151b24; border-left: 1px solid #29313c; }
QLabel#brand { color: #a3ecd7; font-weight: 700; font-size: 16pt; letter-spacing: 1px; }
QLabel#pageTitle { color: #f0f3f6; font-weight: 600; font-size: 20pt; }
QLabel#muted { color: #8996a5; font-size: 9pt; }
QPushButton#sideButton { background: transparent; border: 1px solid transparent; border-radius: 8px; color: #aeb9c6; padding: 10px; text-align: right; }
QPushButton#sideButton:hover { background: #222b36; border-color: #34424c; color: #e7eeef; }
QFrame#card { background: #1b232d; border: 1px solid #303a45; border-radius: 10px; color: #9dabb7; }
QLabel#badge { background: #29251e; border: 1px solid #51412b; border-radius: 12px; color: #e3bd82; padding: 7px 10px; font-size: 9pt; }
QLabel#badge[connected="true"] { background: #1d302b; border-color: #315849; color: #a0e6ce; }
QTextBrowser#messages { background: #141a22; border: 1px solid #2a323e; border-radius: 12px; padding: 8px; color: #dce3e9; selection-background-color: #3a655b; }
QLineEdit#messageInput, QComboBox#modelPicker { background: #1c232d; border: 1px solid #343e4a; border-radius: 9px; padding: 11px 12px; color: #e6ebef; selection-background-color: #367564; }
QLineEdit#messageInput:focus, QComboBox#modelPicker:focus { border-color: #6db9a5; }
QPushButton#sendButton { background: #8ce5ce; border: 0; border-radius: 9px; color: #12372f; font-weight: 600; padding: 10px 21px; }
QPushButton#sendButton:hover { background: #a1f0db; }
QPushButton#sendButton:disabled { background: #526d67; color: #c1d5d0; }
QComboBox#modelPicker QAbstractItemView { background: #202833; color: #e6ebef; selection-background-color: #33564f; }
"""


def main() -> int:
    app = QApplication(sys.argv)
    app.setApplicationName("DOCTOR AI")
    app.setStyle("Fusion")
    app.setStyleSheet(STYLESHEET)
    window = DoctorWindow()
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
