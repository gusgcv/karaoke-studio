import os
import re
import sys
import io
import json
import glob
import time
import uuid
import random
import socket
import shutil
import hashlib
import asyncio
import datetime
import ipaddress
import threading
import subprocess
import traceback
import multiprocessing
from collections import deque
from contextlib import asynccontextmanager

import cv2
import qrcode
import numpy as np
import sounddevice as sd

from pedalboard import (
    Pedalboard, Reverb, Delay, Compressor, NoiseGate,
    HighpassFilter, LowpassFilter, load_plugin
)
from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QLineEdit, QPushButton, QLabel, QSlider, QListWidget, QFrame,
    QDialog, QComboBox, QProgressBar, QGraphicsDropShadowEffect, QScrollArea
)
from PySide6.QtCore import Qt, QTimer, Signal, QEvent
from PySide6.QtGui import QImage, QPixmap, QColor, QPainter, QFont

# --- CONFIGURAÇÕES DE ÁUDIO, REDE E CACHE ---
SAMPLE_RATE = 48000
BLOCK_SIZE = 128
PORTA_SERVIDOR = 8000
MAX_ITENS_CACHE = 20
AUTO_MUTE_SEGUNDOS = 45.0

NOTAS = ["c", "c_sharp", "d", "d_sharp", "e", "f", "f_sharp", "g", "g_sharp", "a", "a_sharp", "b"]
NOTAS_EXIBICAO = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
PERFIL_MAIOR = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
PERFIL_MENOR = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])

_FFMPEG_CONFIGURADO = False


def soft_limiter_inplace(sinal: np.ndarray, threshold: float = 0.72) -> np.ndarray:
    """Limitador de joelho suave in-place para zero alocação extra no callback de áudio."""
    np.nan_to_num(sinal, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
    abs_x = np.abs(sinal)
    acima = abs_x > threshold
    if np.any(acima):
        margem = 1.0 - threshold
        excesso = abs_x[acima] - threshold
        comprimido = threshold + margem * np.tanh(excesso / margem)
        sinal[acima] = np.sign(sinal[acima]) * comprimido
    np.clip(sinal, -0.99, 0.99, out=sinal)
    return sinal


def estimar_pitch_midi(bloco: np.ndarray, sample_rate: int) -> tuple[float | None, float]:
    """Estima a nota MIDI e a confiança harmônica (0..1) via autocorrelação normalizada."""
    x = bloco - np.mean(bloco)
    energia = float(np.dot(x, x))
    if energia < 1e-5:
        return None, 0.0

    min_lag = max(1, int(sample_rate / 1000.0))
    max_lag = min(len(x) - 1, int(sample_rate / 70.0))
    if max_lag <= min_lag:
        return None, 0.0

    corr = np.correlate(x, x, mode='full')[len(x) - 1:]
    trecho = corr[min_lag:max_lag]
    if len(trecho) == 0:
        return None, 0.0

    idx_rel = int(np.argmax(trecho))
    lag = min_lag + idx_rel
    confianca = float(corr[lag] / energia)

    if confianca < 0.42:
        return None, confianca

    if 0 < lag < len(corr) - 1:
        y0, y1, y2 = corr[lag - 1], corr[lag], corr[lag + 1]
        denom = (y0 - 2.0 * y1 + y2)
        if abs(denom) > 1e-9:
            lag_refinado = lag + 0.5 * (y0 - y2) / denom
        else:
            lag_refinado = float(lag)
    else:
        lag_refinado = float(lag)

    freq = sample_rate / max(1.0, lag_refinado)
    midi = 69.0 + 12.0 * np.log2(freq / 440.0)
    return float(midi), confianca


def obter_pasta_base() -> str:
    if getattr(sys, 'frozen', False):
        return os.path.dirname(sys.executable)
    return os.path.dirname(os.path.abspath(__file__))


def obter_pasta_cache() -> str:
    pasta = os.path.join(obter_pasta_base(), "cache_karaoke")
    os.makedirs(pasta, exist_ok=True)
    return pasta


def gerar_chave_cache(url: str, usar_ia_vocal: bool) -> str:
    m = re.search(r'(?:v=|youtu\.be/|shorts/)([A-Za-z0-9_-]{11})', url)
    ident = m.group(1) if m else hashlib.sha1(url.encode("utf-8")).hexdigest()[:12]
    sufixo = "ia" if usar_ia_vocal else "std"
    return f"{ident}_{sufixo}"


def limpar_cache_excedente(max_itens: int = MAX_ITENS_CACHE):
    pasta = obter_pasta_cache()
    metas = glob.glob(os.path.join(pasta, "*.json"))
    if len(metas) <= max_itens:
        return
    metas.sort(key=lambda p: os.path.getmtime(p))
    for meta_antigo in metas[:-max_itens]:
        base = os.path.splitext(meta_antigo)[0]
        for arq in glob.glob(f"{base}.*"):
            remover_caminho_seguro(arq)


def obter_opcoes_base_ytdlp() -> dict:
    opcoes = {
        'quiet': True,
        'no_warnings': True,
        'noplaylist': True,
        'cachedir': False,
        'sleep_interval_requests': 1,
    }
    caminho_cookies = os.path.join(obter_pasta_base(), "cookies.txt")
    if os.path.exists(caminho_cookies):
        opcoes['cookiefile'] = caminho_cookies
    return opcoes

def garantir_ffmpeg():
    global _FFMPEG_CONFIGURADO
    if not _FFMPEG_CONFIGURADO:
        import static_ffmpeg
        static_ffmpeg.add_paths()
        _FFMPEG_CONFIGURADO = True


def localizar_vst() -> tuple[str | None, str]:
    pasta_exe = obter_pasta_base()
    pasta_interna = getattr(sys, "_MEIPASS", pasta_exe)

    locais_busca = [
        pasta_exe,
        os.path.join(pasta_exe, "plugins"),
        pasta_interna,
        os.path.join(pasta_interna, "plugins"),
        r"C:\Program Files\Common Files\VST3\Auburn Sounds",
        r"C:\Program Files\Common Files\VST3\GVST",
        r"C:\Program Files\Common Files\VST3",
        r"C:\Program Files\Common Files\VST3\MeldaProduction\Pitch Shift",
    ]

    nomes_conhecidos = [
        ("Graillon 3.vst3", "graillon"),
        ("Graillon 2.vst3", "graillon"),
        ("Graillon.vst3", "graillon"),
        ("GSnap.vst3", "gsnap"),
        ("MAutoPitch.vst3", "mautopitch"),
    ]

    for pasta in locais_busca:
        if not os.path.isdir(pasta):
            continue
        for nome_arquivo, tipo in nomes_conhecidos:
            caminho = os.path.join(pasta, nome_arquivo)
            if os.path.exists(caminho):
                return caminho, tipo

        for arq in glob.glob(os.path.join(pasta, "*.vst3")):
            nome_low = os.path.basename(arq).lower()
            if "graillon" in nome_low:
                return arq, "graillon"
            if "gsnap" in nome_low:
                return arq, "gsnap"
            if "mautopitch" in nome_low:
                return arq, "mautopitch"

    return None, "nenhum"


VST_PATH, VST_TIPO = localizar_vst()


def obter_ip_local() -> str:
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:
        return "127.0.0.1"


def garantir_certificado_ssl(ip_local: str):
    from cryptography import x509
    from cryptography.x509.oid import NameOID
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import rsa

    pasta_base = obter_pasta_base()
    cert_file = os.path.join(pasta_base, "jam_cert.pem")
    key_file = os.path.join(pasta_base, "jam_key.pem")
    if os.path.exists(cert_file) and os.path.exists(key_file):
        return cert_file, key_file

    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    subject = issuer = x509.Name([
        x509.NameAttribute(NameOID.COMMON_NAME, "KaraokeStudioJam"),
    ])
    cert = (
        x509.CertificateBuilder()
        .subject_name(subject)
        .issuer_name(issuer)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(datetime.datetime.now(datetime.timezone.utc))
        .not_valid_after(datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(days=365))
        .add_extension(
            x509.SubjectAlternativeName([
                x509.DNSName("localhost"),
                x509.IPAddress(ipaddress.ip_address(ip_local)),
            ]),
            critical=False,
        )
        .sign(key, hashes.SHA256())
    )

    with open(key_file, "wb") as f:
        f.write(key.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.TraditionalOpenSSL,
            serialization.NoEncryption()
        ))
    with open(cert_file, "wb") as f:
        f.write(cert.public_bytes(serialization.Encoding.PEM))

    return cert_file, key_file


def detectar_dispositivos_iniciais():
    hostapis = sd.query_hostapis()
    wasapi_idx = next((i for i, h in enumerate(hostapis) if 'WASAPI' in h['name']), None)
    dispositivos = sd.query_devices()

    in_id, out_id = None, None
    in_ch, out_ch = 1, 2
    api_escolhida = wasapi_idx if wasapi_idx is not None else 0

    if wasapi_idx is not None:
        for i, d in enumerate(dispositivos):
            if d['hostapi'] == wasapi_idx and d['max_input_channels'] > 0:
                if 'usb' in d['name'].lower():
                    in_id = i
                    in_ch = 1
                    break
        if in_id is None and hostapis[wasapi_idx]['default_input_device'] >= 0:
            in_id = hostapis[wasapi_idx]['default_input_device']
            in_ch = 1

        if hostapis[wasapi_idx]['default_output_device'] >= 0:
            out_id = hostapis[wasapi_idx]['default_output_device']
            out_ch = min(2, dispositivos[out_id]['max_output_channels'])

    if in_id is None or out_id is None:
        return None, (1, 2), api_escolhida

    return (in_id, out_id), (in_ch, out_ch), api_escolhida


def remover_caminho_seguro(caminho: str):
    if not caminho or not os.path.exists(caminho):
        return
    try:
        if os.path.isdir(caminho):
            shutil.rmtree(caminho, ignore_errors=True)
        else:
            os.remove(caminho)
    except OSError:
        pass


def limpar_titulo_para_letra(titulo: str) -> str:
    limpo = re.sub(r'\(.*?\)|\[.*?\]', '', titulo)
    limpo = re.sub(
        r'(?i)\b(official\s*video|official\s*audio|lyric\s*video|lyrics|karaoke|instrumental|hd|4k|clipe\s*oficial|vídeo\s*oficial|áudio\s*oficial|legendado|tradução)\b',
        '',
        limpo
    )
    limpo = re.sub(r'\s+', ' ', limpo).strip(" -|•")
    return limpo or titulo


def parsear_lrc(lrc_texto: str) -> list:
    if not lrc_texto:
        return []
    linhas = []
    padrao = re.compile(r'\[(\d+):(\d+(?:\.\d+)?)\](.*)')
    for raw in lrc_texto.splitlines():
        m = padrao.match(raw.strip())
        if m:
            minutos = int(m.group(1))
            segundos = float(m.group(2))
            verso = m.group(3).strip()
            tempo_total = minutos * 60.0 + segundos
            linhas.append((tempo_total, verso if verso else "♪"))
    linhas.sort(key=lambda x: x[0])
    return linhas


def intercalar_fila_justa(fila: list) -> list:
    """Ordena a fila em Round-Robin por cantor para impedir monopólio do microfone."""
    if len(fila) <= 2:
        return list(fila)
    grupos = {}
    ordem_cantores = []
    for item in fila:
        chave = item.get("quem", "Convidado").strip().lower()
        if chave not in grupos:
            grupos[chave] = deque()
            ordem_cantores.append(chave)
        grupos[chave].append(item)

    resultado = []
    while len(resultado) < len(fila):
        for chave in ordem_cantores:
            if grupos[chave]:
                resultado.append(grupos[chave].popleft())
    return resultado


def carregar_html_mobile() -> str:
    caminhos = [
        os.path.join(obter_pasta_base(), "mobile_jam.html"),
        os.path.join(getattr(sys, "_MEIPASS", obter_pasta_base()), "mobile_jam.html"),
        os.path.join(os.getcwd(), "mobile_jam.html"),
    ]
    for caminho in caminhos:
        if os.path.isfile(caminho):
            with open(caminho, "r", encoding="utf-8") as f:
                conteudo = f.read().strip()
                if conteudo:
                    return conteudo
                return f"<h1>Erro: {caminho} está vazio (0 bytes). Salve o arquivo no VS Code.</h1>"
    return "<h1>Erro: mobile_jam.html não encontrado na pasta do projeto.</h1>"


# ==================== DIÁLOGOS DESKTOP ====================
class DialogoConfigAudio(QDialog):
    def __init__(self, api_atual: int, device_ids_atuais, sample_rate_atual: int, block_size_atual: int, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Roteamento de Áudio & Dispositivos")
        self.resize(520, 400)
        self.setStyleSheet("""
            QDialog { background-color: #0D0D12; color: #F3F4F6; font-family: 'Segoe UI'; }
            QLabel { color: #D1D5DB; font-size: 13px; }
            QLabel#TituloSecao { color: #A78BFA; font-size: 11px; font-weight: bold; letter-spacing: 1px; }
            QComboBox {
                background-color: #16161F; color: #FFFFFF; border: 1px solid #2D2D3F;
                border-radius: 7px; padding: 9px 12px; font-size: 13px;
            }
            QComboBox:hover { border-color: #8B5CF6; }
            QComboBox QAbstractItemView {
                background-color: #16161F; color: #FFFFFF; selection-background-color: #8B5CF6;
            }
            QPushButton {
                padding: 9px 18px; font-size: 13px; font-weight: bold;
                background-color: #1C1C26; color: #E5E7EB; border: 1px solid #2E2E3E; border-radius: 7px;
            }
            QPushButton:hover { background-color: #262634; border-color: #8B5CF6; }
        """)

        self.hostapis = sd.query_hostapis()
        self.dispositivos = sd.query_devices()
        self.device_ids_atuais = device_ids_atuais
        self.resultado_config = None

        layout = QVBoxLayout(self)
        layout.setContentsMargins(22, 22, 22, 22)
        layout.setSpacing(12)

        lbl_header = QLabel("CONFIGURAÇÃO DE INTERFACE DE ÁUDIO")
        lbl_header.setStyleSheet("color: #FFFFFF; font-size: 15px; font-weight: bold;")
        layout.addWidget(lbl_header)

        lbl_api = QLabel("DRIVER DE ÁUDIO (RECOMENDADO: WINDOWS WASAPI)")
        lbl_api.setObjectName("TituloSecao")
        self.combo_api = QComboBox()
        for idx, api in enumerate(self.hostapis):
            self.combo_api.addItem(api['name'], idx)
        idx_combo_api = self.combo_api.findData(api_atual)
        if idx_combo_api >= 0:
            self.combo_api.setCurrentIndex(idx_combo_api)
        self.combo_api.currentIndexChanged.connect(self._atualizar_listas_dispositivos)
        layout.addWidget(lbl_api)
        layout.addWidget(self.combo_api)

        lbl_in = QLabel("DISPOSITIVO DE ENTRADA (MICROFONE LOCAL)")
        lbl_in.setObjectName("TituloSecao")
        self.combo_entrada = QComboBox()
        layout.addWidget(lbl_in)
        layout.addWidget(self.combo_entrada)

        lbl_out = QLabel("DISPOSITIVO DE SAÍDA (FONES / CAIXA / HDMI TV)")
        lbl_out.setObjectName("TituloSecao")
        self.combo_saida = QComboBox()
        layout.addWidget(lbl_out)
        layout.addWidget(self.combo_saida)

        row_perf = QHBoxLayout()
        row_perf.setSpacing(10)

        col_sr = QVBoxLayout()
        lbl_sr = QLabel("TAXA (SAMPLE RATE)")
        lbl_sr.setObjectName("TituloSecao")
        self.combo_sr = QComboBox()
        self.combo_sr.addItem("48000 Hz (Estúdio / HDMI)", 48000)
        self.combo_sr.addItem("44100 Hz (Compatibilidade)", 44100)
        idx_sr = self.combo_sr.findData(sample_rate_atual)
        if idx_sr >= 0:
            self.combo_sr.setCurrentIndex(idx_sr)
        col_sr.addWidget(lbl_sr)
        col_sr.addWidget(self.combo_sr)

        col_buf = QVBoxLayout()
        lbl_buf = QLabel("BUFFER / LATÊNCIA")
        lbl_buf.setObjectName("TituloSecao")
        self.combo_buffer = QComboBox()
        self.combo_buffer.addItem("64 samples (~1.3 ms • Extremo)", 64)
        self.combo_buffer.addItem("128 samples (~2.6 ms • Recomendado)", 128)
        self.combo_buffer.addItem("256 samples (~5.3 ms • Padrão)", 256)
        self.combo_buffer.addItem("512 samples (~10.6 ms • Sem Estalos)", 512)
        idx_buf = self.combo_buffer.findData(block_size_atual)
        if idx_buf >= 0:
            self.combo_buffer.setCurrentIndex(idx_buf)
        col_buf.addWidget(lbl_buf)
        col_buf.addWidget(self.combo_buffer)

        row_perf.addLayout(col_sr, stretch=1)
        row_perf.addLayout(col_buf, stretch=1)
        layout.addLayout(row_perf)

        layout.addStretch()

        botoes = QHBoxLayout()
        btn_cancelar = QPushButton("Cancelar")
        btn_cancelar.clicked.connect(self.reject)
        btn_aplicar = QPushButton("Aplicar e Reiniciar Áudio")
        btn_aplicar.setStyleSheet("background-color: #8B5CF6; color: #FFFFFF; border: none;")
        btn_aplicar.clicked.connect(self._aplicar)
        botoes.addStretch()
        botoes.addWidget(btn_cancelar)
        botoes.addWidget(btn_aplicar)
        layout.addLayout(botoes)

        self._atualizar_listas_dispositivos()

    def _atualizar_listas_dispositivos(self):
        api_idx = self.combo_api.currentData()
        self.combo_entrada.clear()
        self.combo_saida.clear()
        for i, d in enumerate(self.dispositivos):
            if d['hostapi'] == api_idx:
                if d['max_input_channels'] > 0:
                    self.combo_entrada.addItem(f"[{i}] {d['name']}", i)
                if d['max_output_channels'] > 0:
                    self.combo_saida.addItem(f"[{i}] {d['name']}", i)
        if self.device_ids_atuais:
            idx_in = self.combo_entrada.findData(self.device_ids_atuais[0])
            if idx_in >= 0:
                self.combo_entrada.setCurrentIndex(idx_in)
            idx_out = self.combo_saida.findData(self.device_ids_atuais[1])
            if idx_out >= 0:
                self.combo_saida.setCurrentIndex(idx_out)

    def _aplicar(self):
        in_id = self.combo_entrada.currentData()
        out_id = self.combo_saida.currentData()
        api_idx = self.combo_api.currentData()
        sr = self.combo_sr.currentData()
        buf = self.combo_buffer.currentData()
        if in_id is not None and out_id is not None:
            out_ch = min(2, self.dispositivos[out_id]['max_output_channels'])
            self.resultado_config = {
                "api_idx": api_idx,
                "device_ids": (in_id, out_id),
                "channels": (1, out_ch),
                "sample_rate": sr,
                "block_size": buf,
                "in_nome": self.dispositivos[in_id]['name'],
                "out_nome": self.dispositivos[out_id]['name']
            }
            self.accept()


class DialogoEscolhaVideo(QDialog):
    def __init__(self, resultados: list, usar_ia_vocal: bool, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Selecionar Vídeo")
        self.resize(700, 480)
        self.setStyleSheet("""
            QDialog { background-color: #0D0D12; color: #F3F4F6; font-family: 'Segoe UI'; }
            QListWidget {
                background-color: #13131B; border: 1px solid #262636;
                border-radius: 9px; padding: 8px; font-size: 13px; outline: none;
            }
            QListWidget::item { padding: 11px; border-radius: 6px; margin-bottom: 4px; color: #D1D5DB; }
            QListWidget::item:hover { background-color: #1D1D2B; }
            QListWidget::item:selected { background-color: #8B5CF6; color: #FFFFFF; font-weight: bold; }
            QLineEdit {
                padding: 9px 12px; font-size: 13px; background-color: #16161F;
                color: #FFFFFF; border: 1px solid #2D2D3F; border-radius: 7px;
            }
            QPushButton {
                padding: 9px 18px; font-size: 13px; font-weight: bold;
                background-color: #1C1C26; color: #E5E7EB; border: 1px solid #2E2E3E; border-radius: 7px;
            }
        """)

        self.resultados = resultados
        self.escolhido = None
        self.dueto_com = ""
        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 20, 20, 20)
        layout.setSpacing(12)

        modo_txt = "MODO IA (DEMUCS + VOZ GUIA + LETRA .LRC)" if usar_ia_vocal else "MODO KARAOKÊ PRONTO"
        lbl = QLabel(f"SELECIONE O VÍDEO • {modo_txt}")
        lbl.setStyleSheet("color: #A78BFA; font-size: 12px; font-weight: bold;")
        layout.addWidget(lbl)

        self.lista = QListWidget()
        for item in resultados:
            duracao = item.get("duration")
            tempo_str = f"[{int(duracao)//60:02d}:{int(duracao)%60:02d}]" if duracao else "[--:--]"
            canal = item.get("channel") or item.get("uploader") or "YouTube"
            self.lista.addItem(f"{tempo_str}   {item['title']}   •   {canal}")
        if resultados:
            self.lista.setCurrentRow(0)
        self.lista.itemDoubleClicked.connect(self._confirmar)
        layout.addWidget(self.lista)

        row_dueto = QHBoxLayout()
        lbl_d = QLabel("🤝 Dueto com:")
        lbl_d.setStyleSheet("color: #C4B5FD; font-size: 12px; font-weight: bold;")
        self.input_dueto = QLineEdit()
        self.input_dueto.setPlaceholderText("Opcional: digite o nome do 2º cantor para modo dueto...")
        row_dueto.addWidget(lbl_d)
        row_dueto.addWidget(self.input_dueto, stretch=1)
        layout.addLayout(row_dueto)

        botoes = QHBoxLayout()
        btn_cancelar = QPushButton("Cancelar")
        btn_cancelar.clicked.connect(self.reject)
        btn_confirmar = QPushButton("Adicionar à Fila")
        btn_confirmar.setStyleSheet("background-color: #8B5CF6; color: #FFFFFF; border: none;")
        btn_confirmar.clicked.connect(self._confirmar)
        botoes.addStretch()
        botoes.addWidget(btn_cancelar)
        botoes.addWidget(btn_confirmar)
        layout.addLayout(botoes)

    def _confirmar(self):
        idx = self.lista.currentRow()
        if 0 <= idx < len(self.resultados):
            self.escolhido = self.resultados[idx]
            self.dueto_com = self.input_dueto.text().strip()[:20]
            self.accept()


# ==================== JANELA PRINCIPAL ====================
class KaraokeWindow(QMainWindow):
    sinal_resultados_busca = Signal(list, bool)
    sinal_atualizar_fila = Signal()
    sinal_iniciar_faixa = Signal(dict)
    sinal_tom_alterado = Signal(str)
    sinal_status = Signal(str)
    sinal_enfileirar_remoto = Signal(str, str, bool, str, str)
    sinal_atualizar_clientes_wifi = Signal()
    sinal_status_jam = Signal(str, str)
    sinal_reacao_recebida = Signal(str, int, str)
    sinal_comando_host = Signal(dict)

    def _alternar_maximizar(self):
        if self.isMaximized():
            self.showNormal()
            self.btn_max.setText("□")
        else:
            self.showMaximized()
            self.btn_max.setText("❐")

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton and event.position().y() <= self.top_bar.height():
            self._arrastando_janela = True
            self._pos_mouse_janela = event.globalPosition().toPoint() - self.frameGeometry().topLeft()
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if self._arrastando_janela and self._pos_mouse_janela is not None and not self.isMaximized():
            self.move(event.globalPosition().toPoint() - self._pos_mouse_janela)
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        self._arrastando_janela = False
        self._pos_mouse_janela = None
        super().mouseReleaseEvent(event)

    def __init__(self):
        super().__init__()
        self.setWindowTitle("KARAOKÊ STUDIO PRO • Fila Justa, Voz Guia & Host PIN")
        self.resize(1360, 860)
        self.setWindowFlags(Qt.Window | Qt.FramelessWindowHint)
        self.setAttribute(Qt.WA_TranslucentBackground, False)
        self._arrastando_janela = False
        self._pos_mouse_janela = None
        self._aplicar_estilo_global()
        self._limpar_temporarios_antigos()
        obter_pasta_cache()

        # --- REDE, HOST PIN & CANAIS DE MICROFONES WIFI ---
        self.ip_local = obter_ip_local()
        self.url_jam = f"https://{self.ip_local}:{PORTA_SERVIDOR}"
        self.host_pin = f"{random.randint(1000, 9999)}"
        self.clientes_wifi = {}
        self.lock_clientes_wifi = threading.Lock()

        # --- DISPOSITIVOS DE ÁUDIO ---
        self.sample_rate = SAMPLE_RATE
        self.block_size = BLOCK_SIZE
        self.device_ids, self.device_channels, self.api_atual = detectar_dispositivos_iniciais()

        # --- CADEIA VOCAL & DE-ESSER ---
        self.pre_vocal_ativo = True
        self.deesser_ativo = True
        self.deesser_lp_state = 0.0
        self.deesser_env = 0.0

        self.cadeia_pre_vocal = Pedalboard([
            HighpassFilter(cutoff_frequency_hz=100.0),
            LowpassFilter(cutoff_frequency_hz=7800.0),
            NoiseGate(threshold_db=-33.0, ratio=6.0, release_ms=120.0),
            Compressor(threshold_db=-18.0, ratio=3.0, attack_ms=5.0, release_ms=80.0),
        ])
        self.autotune = None
        self.vst_tipo = VST_TIPO
        if VST_PATH:
            try:
                print(f"Carregando VST3: {VST_PATH}...")
                self.autotune = load_plugin(VST_PATH, initialization_timeout=5.0)
                self._set_vst_param(
                    ["live_mode", "low_latency", "zero_latency", "fast_mode", "disable_lookahead"],
                    1.0,
                    valor_bool=True
                )
                if self.vst_tipo == "graillon":
                    self._set_vst_param(["pitch_tracker_min_freq", "min_frequency"], 110.0)
                    self._set_vst_param(["quality", "oversampling"], 0.0)
                elif self.vst_tipo == "mautopitch":
                    self._set_vst_param(["min_frequency"], 110.0)
                    self._set_vst_param(["quality"], 0.0)
            except Exception as e:
                print(f"Aviso: Falha ou timeout ao carregar VST3 ({e}). Iniciando sem Autotune.")
                self.autotune = None
                self.vst_tipo = "nenhum"
        self.autotune_ativo = self.autotune is not None
        self.ambiencia_ativa = True
        self.reverb = Reverb(room_size=0.45, damping=0.5, wet_level=0.14, dry_level=1.0)
        self.delay = Delay(delay_seconds=0.22, feedback=0.25, mix=0.10)
        self.cadeia_ambiencia = Pedalboard([self.reverb, self.delay])

        # --- ESTADO DE REPRODUÇÃO & VOZ GUIA ---
        self.stream = None
        self.cap = None
        self.fps = 30.0
        self.instrumental_original = None
        self.instrumental = None
        self.guia_vocal_original = None
        self.guia_vocal = None
        self.total_amostras = 0
        self.posicao_atual = 0
        self.tocando = False
        self.pausado = False
        self.arrastando_progresso = False
        self.nivel_vu_mic = 0.0
        self.modo_palco_ativo = False

        # --- LETRAS SINCRONIZADAS & OFFSET ---
        self.letras_ativas = True
        self.letras_atuais = []
        self.offset_letra = 0.0
        self.ultimo_indice_letra = -2
        self.verso_atual_str = ""
        self.verso_proximo_str = ""

        # --- BUFFERS PRÉ-ALOCADOS & ANÁLISE PARA PLACAR ---
        self.buf_pitch = np.zeros(2048, dtype=np.float32)
        self.ultimo_rms_voz = 0.0
        self.ultimo_rms_base = 0.0
        self.contador_frames_ui = 0
        self.notas_escala_atual = set(range(12))

        self.blocos_ativos_musica = 0
        self.blocos_cantados_afinados = 0
        self.soma_precisao_cents = 0.0
        self.blocos_na_escala = 0.0
        self.saldo_reacoes_faixa = 0
        self.reacoes_flutuantes = []

        self.exibindo_placar = False
        self.nota_animada_alvo = 0
        self.nota_animada_atual = 0
        self.ranking_noite = {}

        self.volume_mic_local = 0.85
        self.volume_mic_wifi_master = 0.85
        self.volume_base = 0.60
        self.volume_guia_vocal = 0.0

        self.tom_base_key = 0
        self.tom_base_mode = 1
        self.semitons_ajuste = 0

        # Fila Justa (Round-Robin) + Pré-cache paralelo
        self.fila = []
        self.fila_justa_ativa = True
        self.semaforo_preparo = threading.Semaphore(2)
        self.contador_arquivos = 0
        self.faixa_atual = None

        self._montar_interface()
        self.atualizar_intensidade_autotune(100 if self.autotune else 0)

        # Sinais
        self.sinal_resultados_busca.connect(self._exibir_opcoes_busca)
        self.sinal_atualizar_fila.connect(self._renderizar_fila)
        self.sinal_iniciar_faixa.connect(self._carregar_faixa_na_tela)
        self.sinal_tom_alterado.connect(self._ao_concluir_pitch_shift)
        self.sinal_status.connect(self.lbl_status.setText)
        self.sinal_enfileirar_remoto.connect(self._enfileirar_video_escolhido)
        self.sinal_atualizar_clientes_wifi.connect(self._renderizar_clientes_wifi)
        self.sinal_status_jam.connect(self._atualizar_badge_jam)
        self.sinal_reacao_recebida.connect(self._registrar_reacao_palco)
        self.sinal_comando_host.connect(self._executar_comando_host)

        self.timer_ui = QTimer()
        self.timer_ui.timeout.connect(self.atualizar_interface_tempo_real)
        self.timer_ui.start(33)

        self.timer_placar = QTimer()
        self.timer_placar.timeout.connect(self._animar_placar_final)

        self.iniciar_stream_audio()
        self.lbl_dispositivo_ativo.setText(self._texto_dispositivos_ativos())
        self._iniciar_servidor_jam()

    def _atualizar_badge_jam(self, texto: str, cor: str):
        self.lbl_jam_status.setText(texto)
        self.lbl_jam_status.setStyleSheet(f"color: {cor}; font-size: 10px; font-weight: 800;")

    def _gerar_pixmap_qrcode(self, url: str) -> QPixmap:
        qr = qrcode.QRCode(version=1, box_size=4, border=2)
        qr.add_data(url)
        qr.make(fit=True)
        img_pil = qr.make_image(fill_color="#FFFFFF", back_color="#12121A").convert("RGB")
        buf = io.BytesIO()
        img_pil.save(buf, format="PNG")
        qimg = QImage.fromData(buf.getvalue())
        return QPixmap.fromImage(qimg).scaled(112, 112, Qt.KeepAspectRatio, Qt.SmoothTransformation)

    def _obter_ranking_ordenado(self) -> list:
        lista = [
            {"nome": nome, "melhor": dados["melhor"], "musicas": dados["musicas"]}
            for nome, dados in self.ranking_noite.items()
        ]
        lista.sort(key=lambda x: (x["melhor"], x["musicas"]), reverse=True)
        return lista

    def _executar_comando_host(self, cmd: dict):
        acao = cmd.get("action")
        if acao == "pause_toggle":
            self.alternar_pause()
        elif acao == "skip":
            self.tocar_proxima_da_fila()
        elif acao == "pitch_delta":
            self.alterar_tom_manual(int(cmd.get("delta", 0)))
        elif acao == "vol_base":
            self.slider_vol_base.setValue(max(0, min(100, int(cmd.get("val", 60)))))
        elif acao == "vol_mic_local":
            self.slider_vol_mic_local.setValue(max(0, min(150, int(cmd.get("val", 85)))))
        elif acao == "vol_mic_wifi":
            self.slider_vol_mic_wifi.setValue(max(0, min(150, int(cmd.get("val", 85)))))
        elif acao == "vol_guia":
            self.slider_vol_guia.setValue(max(0, min(60, int(cmd.get("val", 0)))))
        elif acao == "toggle_mute":
            cid = cmd.get("cid", "")
            if cid:
                self._alternar_mute_cliente(cid)

    def _iniciar_servidor_jam(self):
        self.sinal_status_jam.emit("● INICIANDO...", "#FBBF24")

        def rodar_uvicorn():
            try:
                import uvicorn
                from fastapi import FastAPI, WebSocket, WebSocketDisconnect
                from fastapi.responses import HTMLResponse
                from pydantic import BaseModel

                if sys.stdout is None:
                    sys.stdout = open(os.devnull, "w")
                if sys.stderr is None:
                    sys.stderr = open(os.devnull, "w")

                class BuscaPayload(BaseModel):
                    query: str
                    usar_ia: bool = False

                class FilaPayload(BaseModel):
                    title: str
                    url: str
                    usar_ia: bool = False
                    quem: str = "Convidado"
                    dueto_com: str = ""

                class ReacaoPayload(BaseModel):
                    emoji: str
                    peso: int = 1
                    quem: str = "Convidado"

                class HostPayload(BaseModel):
                    pin: str
                    action: str
                    delta: int = 0
                    val: int = 0
                    cid: str = ""

                janela_ref = self

                @asynccontextmanager
                async def lifespan(app: FastAPI):
                    janela_ref.sinal_status_jam.emit("● ONLINE", "#34D399")
                    yield

                app_web = FastAPI(lifespan=lifespan)

                @app_web.get("/", response_class=HTMLResponse)
                async def pagina_mobile():
                    return carregar_html_mobile()

                @app_web.post("/api/search")
                async def api_search(payload: BuscaPayload):
                    import yt_dlp
                    opcoes = obter_opcoes_base_ytdlp()
                    opcoes['extract_flat'] = True
                    termo = payload.query if payload.usar_ia else f"{payload.query} karaoke"
                    loop = asyncio.get_event_loop()

                    def _buscar():
                        try:
                            with yt_dlp.YoutubeDL(opcoes) as ydl:
                                info = ydl.extract_info(f"ytsearch6:{termo}", download=False)
                        except Exception:
                            opcoes_fb = dict(opcoes)
                            opcoes_fb.pop('cookiesfrombrowser', None)
                            with yt_dlp.YoutubeDL(opcoes_fb) as ydl:
                                info = ydl.extract_info(f"ytsearch6:{termo}", download=False)
                        resultados = []
                        for e in info.get('entries', []):
                            if e:
                                url = e.get("url") or f"https://www.youtube.com/watch?v={e['id']}"
                                resultados.append({"title": e["title"], "url": url})
                        return resultados

                    res = await loop.run_in_executor(None, _buscar)
                    return {"resultados": res}

                @app_web.post("/api/queue")
                async def api_add_queue(payload: FilaPayload):
                    janela_ref.sinal_enfileirar_remoto.emit(
                        payload.title, payload.url, payload.usar_ia, payload.quem, payload.dueto_com
                    )
                    return {"ok": True}

                @app_web.post("/api/react")
                async def api_react(payload: ReacaoPayload):
                    janela_ref.sinal_reacao_recebida.emit(
                        payload.emoji[:4], int(payload.peso), payload.quem[:20]
                    )
                    return {"ok": True}

                @app_web.post("/api/host")
                async def api_host(payload: HostPayload):
                    if payload.pin != janela_ref.host_pin:
                        return {"ok": False}
                    if payload.action != "ping":
                        janela_ref.sinal_comando_host.emit(payload.model_dump())
                    return {"ok": True}

                @app_web.get("/api/state")
                async def api_get_state():
                    with janela_ref.lock_clientes_wifi:
                        clientes_lista = [
                            {
                                "cid": cid,
                                "nome": info["nome"],
                                "muted": info["muted"],
                                "auto_muted": info.get("auto_muted", False),
                            }
                            for cid, info in janela_ref.clientes_wifi.items()
                        ]
                    return {
                        "tocando": janela_ref.tocando,
                        "letra": {
                            "atual": janela_ref.verso_atual_str if janela_ref.letras_ativas else "",
                            "proxima": janela_ref.verso_proximo_str if janela_ref.letras_ativas else ""
                        },
                        "fila": [
                            {
                                "titulo": f["titulo"],
                                "etapa": f["etapa"],
                                "dueto": bool(f.get("dueto_com")),
                                "cantores_label": f["cantores_label"]
                            }
                            for f in janela_ref.fila
                        ],
                        "ranking": janela_ref._obter_ranking_ordenado(),
                        "host": {
                            "semitons": janela_ref.semitons_ajuste,
                            "clientes": clientes_lista,
                        }
                    }

                @app_web.websocket("/ws/mic")
                async def ws_mic(websocket: WebSocket):
                    await websocket.accept()
                    sr_cliente = int(websocket.query_params.get("sr", "48000"))
                    nome_cliente = websocket.query_params.get("nome", "Convidado").strip()[:20] or "Convidado"
                    cid = uuid.uuid4().hex[:8]
                    agora = time.monotonic()

                    with janela_ref.lock_clientes_wifi:
                        janela_ref.clientes_wifi[cid] = {
                            "nome": nome_cliente,
                            "chunks": deque(maxlen=6),
                            "sobra": np.empty(0, dtype=np.float32),
                            "buffering": True,
                            "em_silencio": True,
                            "vol": 1.0,
                            "muted": False,
                            "auto_muted": False,
                            "ultimo_som": agora,
                        }
                    janela_ref.sinal_atualizar_clientes_wifi.emit()

                    try:
                        while True:
                            msg = await websocket.receive()
                            if msg["type"] == "websocket.disconnect":
                                break
                            if "text" in msg and msg["text"]:
                                try:
                                    dados_txt = json.loads(msg["text"])
                                    if dados_txt.get("type") == "rename":
                                        novo_nome = str(dados_txt.get("nome", "")).strip()[:20]
                                        if novo_nome:
                                            with janela_ref.lock_clientes_wifi:
                                                if cid in janela_ref.clientes_wifi:
                                                    janela_ref.clientes_wifi[cid]["nome"] = novo_nome
                                            janela_ref.sinal_atualizar_clientes_wifi.emit()
                                except Exception:
                                    pass
                                continue

                            data = msg.get("bytes")
                            if not data:
                                continue

                            samples = np.frombuffer(data, dtype=np.int16).astype(np.float32) / 32768.0
                            if sr_cliente != janela_ref.sample_rate and len(samples) > 1:
                                novo_len = max(1, int(round(len(samples) * janela_ref.sample_rate / sr_cliente)))
                                x_old = np.linspace(0.0, 1.0, len(samples), endpoint=False)
                                x_new = np.linspace(0.0, 1.0, novo_len, endpoint=False)
                                samples = np.interp(x_new, x_old, samples).astype(np.float32)

                            pico = float(np.max(np.abs(samples))) if len(samples) > 0 else 0.0
                            ts_agora = time.monotonic()
                            atualizar_ui = False

                            with janela_ref.lock_clientes_wifi:
                                cliente = janela_ref.clientes_wifi.get(cid)
                                if cliente:
                                    if pico > 0.025:
                                        cliente["ultimo_som"] = ts_agora
                                        if cliente.get("auto_muted"):
                                            cliente["auto_muted"] = False
                                            cliente["muted"] = False
                                            atualizar_ui = True
                                    elif not cliente["muted"] and (ts_agora - cliente["ultimo_som"]) > AUTO_MUTE_SEGUNDOS:
                                        cliente["muted"] = True
                                        cliente["auto_muted"] = True
                                        atualizar_ui = True

                                    cliente["chunks"].append(samples)
                                    if cliente["buffering"] and len(cliente["chunks"]) >= 2:
                                        cliente["buffering"] = False

                            if atualizar_ui:
                                janela_ref.sinal_atualizar_clientes_wifi.emit()

                    except WebSocketDisconnect:
                        pass
                    finally:
                        with janela_ref.lock_clientes_wifi:
                            janela_ref.clientes_wifi.pop(cid, None)
                        janela_ref.sinal_atualizar_clientes_wifi.emit()

                cert_file, key_file = garantir_certificado_ssl(self.ip_local)
                uvicorn.run(
                    app_web,
                    host="0.0.0.0",
                    port=PORTA_SERVIDOR,
                    ssl_keyfile=key_file,
                    ssl_certfile=cert_file,
                    log_config=None,
                    log_level="error"
                )
            except Exception as e:
                traceback.print_exc()
                motivo = str(e).splitlines()[0][:28] if str(e) else "Falha SSL/Porta"
                self.sinal_status_jam.emit(f"● ERRO: {motivo}", "#F87171")

        threading.Thread(target=rodar_uvicorn, daemon=True).start()

    def _aplicar_estilo_global(self):
        self.setStyleSheet("""
            QMainWindow, QWidget {
                background-color: #08080C;
                color: #F4F4F8;
                font-family: 'Segoe UI Variable', 'Segoe UI', 'Inter', sans-serif;
            }
            QFrame#TopBar {
                background-color: #0E0E15;
                border-bottom: 1px solid rgba(255, 255, 255, 0.07);
            }
            QFrame#RackCard {
                background-color: #101018;
                border: 1px solid rgba(255, 255, 255, 0.06);
                border-radius: 14px;
            }
            QFrame#SubModule {
                background-color: #14141E;
                border: 1px solid rgba(255, 255, 255, 0.06);
                border-radius: 11px;
            }
            QLabel#BadgeLogo {
                background-color: rgba(124, 58, 237, 0.18);
                color: #DDD6FE;
                border: 1px solid rgba(139, 92, 246, 0.45);
                border-radius: 7px;
                padding: 5px 12px;
                font-size: 11px;
                font-weight: 800;
                letter-spacing: 1.4px;
            }
            QLabel#ModuleTitle {
                color: #A78BFA;
                font-size: 10px;
                font-weight: 800;
                letter-spacing: 1.2px;
            }
            QLabel#TimePill {
                background-color: rgba(255, 255, 255, 0.04);
                border: 1px solid rgba(255, 255, 255, 0.08);
                border-radius: 6px;
                padding: 3px 8px;
                color: #E5E7EB;
                font-family: 'Consolas', monospace;
                font-size: 11px;
            }
            QLineEdit {
                padding: 9px 14px;
                font-size: 13px;
                background-color: #151520;
                color: #FFFFFF;
                border: 1px solid rgba(255, 255, 255, 0.08);
                border-radius: 9px;
            }
            QLineEdit:focus {
                border: 1px solid #8B5CF6;
                background-color: #1A1A27;
            }
            QComboBox {
                background-color: #151520;
                color: #E5E7EB;
                border: 1px solid rgba(255, 255, 255, 0.08);
                border-radius: 8px;
                padding: 6px 10px;
                font-size: 12px;
                font-weight: 600;
            }
            QComboBox:hover { border-color: rgba(167, 139, 250, 0.6); }
            QComboBox QAbstractItemView {
                background-color: #14141E;
                color: #FFFFFF;
                border: 1px solid rgba(255, 255, 255, 0.1);
                selection-background-color: #7C3AED;
            }
            QPushButton {
                padding: 7px 12px;
                font-size: 12px;
                font-weight: 600;
                background-color: rgba(255, 255, 255, 0.05);
                color: #E5E7EB;
                border: 1px solid rgba(255, 255, 255, 0.08);
                border-radius: 8px;
            }
            QPushButton:hover {
                background-color: rgba(139, 92, 246, 0.16);
                border-color: rgba(167, 139, 250, 0.55);
                color: #FFFFFF;
            }
            QPushButton:pressed {
                background-color: rgba(139, 92, 246, 0.28);
            }
            QPushButton:disabled {
                color: #4B4B63;
                background-color: rgba(255, 255, 255, 0.02);
                border-color: rgba(255, 255, 255, 0.03);
            }
            QPushButton#BtnRoxo {
                background-color: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #7C3AED, stop:1 #A855F7);
                color: #FFFFFF;
                border: none;
                padding: 9px 18px;
                font-weight: 700;
                border-radius: 9px;
            }
            QPushButton#BtnRoxo:hover {
                background-color: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #8B5CF6, stop:1 #C084FC);
            }
            QPushButton#BtnPreset {
                padding: 4px 8px;
                font-size: 11px;
                background-color: rgba(255, 255, 255, 0.04);
                border: 1px solid rgba(255, 255, 255, 0.08);
                border-radius: 6px;
                color: #C4B5FD;
            }
            QPushButton#BtnPreset:hover {
                background-color: #7C3AED;
                border-color: #7C3AED;
                color: #FFFFFF;
            }
            QPushButton#BtnWin {
                background: transparent;
                border: none;
                color: #9CA3AF;
                font-size: 14px;
                font-weight: 700;
                border-radius: 6px;
                padding: 0;
            }
            QPushButton#BtnWin:hover {
                background-color: rgba(255, 255, 255, 0.08);
                color: #FFFFFF;
            }
            QPushButton#BtnWinClose {
                background: transparent;
                border: none;
                color: #9CA3AF;
                font-size: 14px;
                font-weight: 700;
                border-radius: 6px;
                padding: 0;
            }
            QPushButton#BtnWinClose:hover {
                background-color: #EF4444;
                color: #FFFFFF;
            }
            QListWidget {
                background-color: #0B0B11;
                border: 1px solid rgba(255, 255, 255, 0.06);
                border-radius: 10px;
                padding: 6px;
                font-size: 12px;
                outline: none;
            }
            QListWidget::item {
                padding: 9px;
                border-radius: 8px;
                margin-bottom: 4px;
                background-color: #14141E;
                border: 1px solid rgba(255, 255, 255, 0.05);
                color: #E5E7EB;
            }
            QListWidget::item:hover {
                background-color: #1B1B29;
                border-color: rgba(139, 92, 246, 0.35);
            }
            QListWidget::item:selected {
                background-color: rgba(124, 58, 237, 0.22);
                border: 1px solid #8B5CF6;
                color: #FFFFFF;
            }
            QSlider::groove:horizontal {
                height: 5px;
                background-color: rgba(255, 255, 255, 0.08);
                border-radius: 3px;
            }
            QSlider::sub-page:horizontal {
                background-color: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #7C3AED, stop:1 #EC4899);
                border-radius: 3px;
            }
            QSlider::handle:horizontal {
                background-color: #FFFFFF;
                border: 2px solid #8B5CF6;
                width: 13px;
                height: 13px;
                margin: -5px 0;
                border-radius: 7px;
            }
            QProgressBar#VuMeter {
                background-color: rgba(255, 255, 255, 0.05);
                border: 1px solid rgba(255, 255, 255, 0.08);
                border-radius: 4px;
                height: 8px;
            }
            QProgressBar#VuMeter::chunk {
                background-color: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #7C3AED, stop:0.65 #A855F7, stop:1 #EC4899);
                border-radius: 3px;
            }
        """)

    def _limpar_temporarios_antigos(self):
        pasta_base = obter_pasta_base()
        for padrao in ["faixa_*.*", "karaoke_atual.*", "instrumental.*", "temp_demucs_*"]:
            for caminho in glob.glob(os.path.join(pasta_base, padrao)):
                remover_caminho_seguro(caminho)

    def _montar_interface(self):
        central = QWidget()
        self.setCentralWidget(central)
        layout_mestre = QVBoxLayout(central)
        layout_mestre.setContentsMargins(0, 0, 0, 0)
        layout_mestre.setSpacing(0)

        # ==================== BARRA SUPERIOR ====================
        self.top_bar = QFrame()
        self.top_bar.setObjectName("TopBar")
        self.top_bar.setFixedHeight(64)
        layout_top = QHBoxLayout(self.top_bar)
        layout_top.setContentsMargins(20, 10, 20, 10)
        layout_top.setSpacing(10)

        lbl_logo = QLabel("KARAOKÊ STUDIO")
        lbl_logo.setObjectName("BadgeLogo")
        layout_top.addWidget(lbl_logo)

        # Separador sutil + controles de janela integrados
        sep = QFrame()
        sep.setFixedSize(1, 24)
        sep.setStyleSheet("background-color: rgba(255, 255, 255, 0.08); border: none;")
        layout_top.addWidget(sep)

        btn_min = QPushButton("—")
        btn_min.setObjectName("BtnWin")
        btn_min.setFixedSize(32, 28)
        btn_min.clicked.connect(self.showMinimized)

        self.btn_max = QPushButton("□")
        self.btn_max.setObjectName("BtnWin")
        self.btn_max.setFixedSize(32, 28)
        self.btn_max.clicked.connect(self._alternar_maximizar)

        btn_close = QPushButton("✕")
        btn_close.setObjectName("BtnWinClose")
        btn_close.setFixedSize(32, 28)
        btn_close.clicked.connect(self.close)

        layout_top.addWidget(btn_min)
        layout_top.addWidget(self.btn_max)
        layout_top.addWidget(btn_close)

        self.input_musica = QLineEdit()
        self.input_musica.setPlaceholderText("Pesquisar música no YouTube (ex: Goosebumps, Evidências)...")
        self.input_musica.returnPressed.connect(self.pesquisar_opcoes_musica)
        layout_top.addWidget(self.input_musica, stretch=1)

        self.combo_modo_busca = QComboBox()
        self.combo_modo_busca.setFixedWidth(245)
        self.combo_modo_busca.addItem("🎤 Karaokê Pronto (Rápido)", False)
        self.combo_modo_busca.addItem("🤖 IA: Remover Voz + Voz Guia + LRC", True)
        layout_top.addWidget(self.combo_modo_busca)

        self.btn_buscar = QPushButton("Buscar Faixa")
        self.btn_buscar.setObjectName("BtnRoxo")
        self.btn_buscar.clicked.connect(self.pesquisar_opcoes_musica)
        layout_top.addWidget(self.btn_buscar)

        self.btn_limpar_cache = QPushButton("🗑 Cache")
        self.btn_limpar_cache.setToolTip("Apaga músicas salvas em cache para forçar novo download/processamento")
        self.btn_limpar_cache.clicked.connect(self.limpar_cache_manual)
        layout_top.addWidget(self.btn_limpar_cache)

        self.btn_reset_audio = QPushButton("🔄 Reset Áudio")
        self.btn_reset_audio.setToolTip("Reinicia o driver de áudio e limpa buffers do VST3")
        self.btn_reset_audio.clicked.connect(self.reiniciar_motor_audio)
        layout_top.addWidget(self.btn_reset_audio)

        self.btn_config_audio = QPushButton("⚙ Áudio")
        self.btn_config_audio.clicked.connect(self.abrir_config_audio)
        layout_top.addWidget(self.btn_config_audio)

        layout_mestre.addWidget(self.top_bar)

        # ==================== ÁREA CENTRAL + SIDEBAR ====================
        corpo = QWidget()
        self.layout_corpo = QHBoxLayout(corpo)
        self.layout_corpo.setContentsMargins(18, 16, 18, 18)
        self.layout_corpo.setSpacing(16)

        col_palco = QVBoxLayout()
        col_palco.setSpacing(12)

        self.barra_telemetria = QWidget()
        lay_tel = QHBoxLayout(self.barra_telemetria)
        lay_tel.setContentsMargins(0, 0, 0, 0)

        self.lbl_status = QLabel("Sistema pronto • Escaneie o QR Code ao lado para entrar na Jam Wi-Fi")
        self.lbl_status.setStyleSheet("color: #C4B5FD; font-size: 13px; font-weight: 600;")

        self.lbl_dispositivo_ativo = QLabel(self._texto_dispositivos_ativos())
        self.lbl_dispositivo_ativo.setStyleSheet("color: #6B7280; font-size: 11px;")

        lay_tel.addWidget(self.lbl_status)
        lay_tel.addStretch()
        lay_tel.addWidget(self.lbl_dispositivo_ativo)
        col_palco.addWidget(self.barra_telemetria)

        # Tela de Vídeo com Overlays limpos (Placar + Teleprompter)
        self.lbl_video = QLabel("AGUARDANDO FAIXA INSTRUMENTAL\n\n(Duplo clique ou F11 para Modo Palco)")
        self.lbl_video.setAlignment(Qt.AlignCenter)
        self.lbl_video.setStyleSheet("""
            background-color: #050508; border: 1px solid #242436; border-radius: 12px;
            font-size: 14px; font-weight: 700; letter-spacing: 1.5px; color: #3F3F55;
        """)
        self.lbl_video.setMinimumHeight(360)
        self.lbl_video.installEventFilter(self)

        lay_overlay = QVBoxLayout(self.lbl_video)
        lay_overlay.setContentsMargins(20, 14, 20, 20)
        lay_overlay.addStretch()

        # Placar Final
        self.box_placar = QFrame()
        self.box_placar.setStyleSheet("""
            QFrame {
                background-color: rgba(14, 12, 24, 242);
                border: 2px solid #8B5CF6;
                border-radius: 16px;
            }
        """)
        self.box_placar.setVisible(False)
        lay_placar = QVBoxLayout(self.box_placar)
        lay_placar.setContentsMargins(32, 22, 32, 22)
        lay_placar.setSpacing(6)

        self.lbl_placar_cantor = QLabel("CANTOR: CONVIDADO")
        self.lbl_placar_cantor.setAlignment(Qt.AlignCenter)
        self.lbl_placar_cantor.setStyleSheet("color: #C4B5FD; font-size: 14px; font-weight: 800; letter-spacing: 1.5px; border: none;")

        self.lbl_placar_nota = QLabel("98")
        self.lbl_placar_nota.setAlignment(Qt.AlignCenter)
        self.lbl_placar_nota.setStyleSheet("color: #FFFFFF; font-size: 64px; font-weight: 900; border: none;")

        self.lbl_placar_titulo = QLabel("LENDA DO PALCO!")
        self.lbl_placar_titulo.setAlignment(Qt.AlignCenter)
        self.lbl_placar_titulo.setStyleSheet("color: #F472B6; font-size: 18px; font-weight: 800; border: none;")

        self.lbl_placar_detalhes = QLabel("Afinação: 0% • No Tom: 0% • Participação: 0%")
        self.lbl_placar_detalhes.setAlignment(Qt.AlignCenter)
        self.lbl_placar_detalhes.setStyleSheet("color: #9CA3AF; font-size: 12px; font-weight: 600; margin-top: 4px; border: none;")

        lay_placar.addWidget(self.lbl_placar_cantor)
        lay_placar.addWidget(self.lbl_placar_nota)
        lay_placar.addWidget(self.lbl_placar_titulo)
        lay_placar.addWidget(self.lbl_placar_detalhes)
        lay_overlay.addWidget(self.box_placar, alignment=Qt.AlignCenter)

        lay_overlay.addStretch()

        # Teleprompter de Letras
        self.box_teleprompter = QFrame()
        self.box_teleprompter.setStyleSheet("""
            QFrame {
                background-color: rgba(9, 9, 14, 215);
                border: 1px solid rgba(139, 92, 246, 130);
                border-radius: 12px;
            }
        """)
        self.box_teleprompter.setVisible(False)
        lay_tp = QVBoxLayout(self.box_teleprompter)
        lay_tp.setContentsMargins(18, 10, 18, 10)
        lay_tp.setSpacing(4)

        self.lbl_letra_atual = QLabel("")
        self.lbl_letra_atual.setAlignment(Qt.AlignCenter)
        self.lbl_letra_atual.setWordWrap(True)
        self.lbl_letra_atual.setStyleSheet(
            "color: #FFFFFF; font-size: 22px; font-weight: 800; background: transparent; border: none;"
        )

        self.lbl_letra_proxima = QLabel("")
        self.lbl_letra_proxima.setAlignment(Qt.AlignCenter)
        self.lbl_letra_proxima.setWordWrap(True)
        self.lbl_letra_proxima.setStyleSheet(
            "color: #A78BFA; font-size: 14px; font-weight: 600; background: transparent; border: none;"
        )

        lay_tp.addWidget(self.lbl_letra_atual)
        lay_tp.addWidget(self.lbl_letra_proxima)
        lay_overlay.addWidget(self.box_teleprompter)

        sombra = QGraphicsDropShadowEffect()
        sombra.setBlurRadius(25)
        sombra.setColor(QColor(139, 92, 246, 35))
        sombra.setOffset(0, 4)
        self.lbl_video.setGraphicsEffect(sombra)
        col_palco.addWidget(self.lbl_video, stretch=1)

        # --- RACK DE TRANSPORTE + SINCRONIA DE LETRA ---
        self.rack_transporte = QFrame()
        self.rack_transporte.setObjectName("RackCard")
        layout_transp = QHBoxLayout(self.rack_transporte)
        layout_transp.setContentsMargins(14, 10, 14, 10)
        layout_transp.setSpacing(8)

        self.btn_play_pause = QPushButton("⏸ Pausar")
        self.btn_play_pause.setFixedWidth(88)
        self.btn_play_pause.clicked.connect(self.alternar_pause)

        self.btn_proxima = QPushButton("⏭ Pular")
        self.btn_proxima.setFixedWidth(78)
        self.btn_proxima.clicked.connect(self.tocar_proxima_da_fila)

        self.lbl_tempo_atual = QLabel("00:00")
        self.lbl_tempo_atual.setObjectName("TimePill")

        self.slider_progresso = QSlider(Qt.Horizontal)
        self.slider_progresso.setRange(0, 100)
        self.slider_progresso.sliderPressed.connect(self._iniciar_arraste_tempo)
        self.slider_progresso.sliderReleased.connect(self._finalizar_arraste_tempo)

        self.lbl_tempo_total = QLabel("00:00")
        self.lbl_tempo_total.setObjectName("TimePill")

        self.btn_toggle_letra = QPushButton("📝 Letra: ON")
        self.btn_toggle_letra.clicked.connect(self.alternar_exibicao_letra)

        btn_sync_menos = QPushButton("-0.5s")
        btn_sync_menos.setObjectName("BtnPreset")
        btn_sync_menos.setToolTip("Atrasar letra em 0.5s")
        btn_sync_menos.clicked.connect(lambda: self.ajustar_offset_letra(-0.5))

        self.lbl_offset_letra = QLabel("0.0s")
        self.lbl_offset_letra.setStyleSheet("color: #A78BFA; font-family: 'Consolas', monospace; font-size: 11px; font-weight: bold;")

        btn_sync_mais = QPushButton("+0.5s")
        btn_sync_mais.setObjectName("BtnPreset")
        btn_sync_mais.setToolTip("Adiantar letra em 0.5s")
        btn_sync_mais.clicked.connect(lambda: self.ajustar_offset_letra(0.5))

        self.btn_palco = QPushButton("⛶ Palco")
        self.btn_palco.clicked.connect(self.alternar_modo_palco)

        layout_transp.addWidget(self.btn_play_pause)
        layout_transp.addWidget(self.btn_proxima)
        layout_transp.addWidget(self.lbl_tempo_atual)
        layout_transp.addWidget(self.slider_progresso)
        layout_transp.addWidget(self.lbl_tempo_total)
        layout_transp.addWidget(self.btn_toggle_letra)
        layout_transp.addWidget(btn_sync_menos)
        layout_transp.addWidget(self.lbl_offset_letra)
        layout_transp.addWidget(btn_sync_mais)
        layout_transp.addWidget(self.btn_palco)
        col_palco.addWidget(self.rack_transporte)

        # --- DECK INFERIOR: 3 MÓDULOS ---
        self.deck_modulos = QWidget()
        lay_deck = QHBoxLayout(self.deck_modulos)
        lay_deck.setContentsMargins(0, 0, 0, 0)
        lay_deck.setSpacing(12)

        # Módulo 1: Autotune
        mod_autotune = QFrame()
        mod_autotune.setObjectName("SubModule")
        lay_at = QVBoxLayout(mod_autotune)
        lay_at.setContentsMargins(14, 12, 14, 12)
        lay_at.setSpacing(8)

        topo_at = QHBoxLayout()
        nome_vst_badge = f"AUTOTUNE ({self.vst_tipo.upper()})" if self.autotune else "AUTOTUNE ENGINE"
        lbl_t_at = QLabel(nome_vst_badge)
        lbl_t_at.setObjectName("ModuleTitle")
        self.lbl_autotune_val = QLabel("100% • TRAVIS" if self.autotune else "SEM VST3")
        self.lbl_autotune_val.setStyleSheet("color: #E9D5FF; font-size: 12px; font-weight: bold;")
        topo_at.addWidget(lbl_t_at)
        topo_at.addStretch()
        topo_at.addWidget(self.lbl_autotune_val)
        lay_at.addLayout(topo_at)

        self.slider_autotune = QSlider(Qt.Horizontal)
        self.slider_autotune.setRange(0, 100)
        self.slider_autotune.setValue(100 if self.autotune else 0)
        self.slider_autotune.setEnabled(self.autotune is not None)
        self.slider_autotune.valueChanged.connect(self.atualizar_intensidade_autotune)
        lay_at.addWidget(self.slider_autotune)

        presets_at = QHBoxLayout()
        presets_at.setSpacing(6)
        for texto, val in [("0% Limpo", 0), ("45% Sutil", 45), ("100% Travis", 100)]:
            b = QPushButton(texto)
            b.setObjectName("BtnPreset")
            b.setEnabled(self.autotune is not None)
            b.clicked.connect(lambda checked=False, v=val: self.slider_autotune.setValue(v))
            presets_at.addWidget(b)
        lay_at.addLayout(presets_at)

        # Módulo 2: Escala & Transposição
        mod_pitch = QFrame()
        mod_pitch.setObjectName("SubModule")
        lay_pitch = QVBoxLayout(mod_pitch)
        lay_pitch.setContentsMargins(14, 12, 14, 12)
        lay_pitch.setSpacing(8)

        topo_pitch = QHBoxLayout()
        lbl_t_pitch = QLabel("ESCALA & TRANSPOSIÇÃO")
        lbl_t_pitch.setObjectName("ModuleTitle")
        self.lbl_semitons_badge = QLabel("0 st")
        self.lbl_semitons_badge.setStyleSheet("color: #C4B5FD; font-size: 11px; font-weight: bold;")
        topo_pitch.addWidget(lbl_t_pitch)
        topo_pitch.addStretch()
        topo_pitch.addWidget(self.lbl_semitons_badge)
        lay_pitch.addLayout(topo_pitch)

        seletores_escala = QHBoxLayout()
        seletores_escala.setSpacing(6)
        self.combo_nota_escala = QComboBox()
        for idx, nota in enumerate(NOTAS_EXIBICAO):
            self.combo_nota_escala.addItem(f"Tom: {nota}", idx)
        self.combo_nota_escala.currentIndexChanged.connect(self._ao_mudar_escala_manual)

        self.combo_modo_escala = QComboBox()
        self.combo_modo_escala.addItem("Maior", 1)
        self.combo_modo_escala.addItem("Menor", 0)
        self.combo_modo_escala.addItem("Cromático", 2)
        self.combo_modo_escala.currentIndexChanged.connect(self._ao_mudar_escala_manual)

        seletores_escala.addWidget(self.combo_nota_escala, stretch=1)
        seletores_escala.addWidget(self.combo_modo_escala, stretch=1)
        lay_pitch.addLayout(seletores_escala)

        botoes_tom = QHBoxLayout()
        botoes_tom.setSpacing(8)
        self.btn_tom_menos = QPushButton("-1 Semitom")
        self.btn_tom_menos.clicked.connect(lambda: self.alterar_tom_manual(-1))
        self.btn_tom_mais = QPushButton("+1 Semitom")
        self.btn_tom_mais.clicked.connect(lambda: self.alterar_tom_manual(1))
        botoes_tom.addWidget(self.btn_tom_menos)
        botoes_tom.addWidget(self.btn_tom_mais)
        lay_pitch.addLayout(botoes_tom)

        # Módulo 3: Mixer Master & Voz Guia
        mod_mixer = QFrame()
        mod_mixer.setObjectName("SubModule")
        lay_mix = QVBoxLayout(mod_mixer)
        lay_mix.setContentsMargins(14, 10, 14, 10)
        lay_mix.setSpacing(4)

        topo_mix = QHBoxLayout()
        lbl_t_mix = QLabel("MIXER MASTER")
        lbl_t_mix.setObjectName("ModuleTitle")

        self.btn_deesser = QPushButton("De-Ess: ON")
        self.btn_deesser.setObjectName("BtnPreset")
        self.btn_deesser.setToolTip("Suaviza sibilância aguda de 'S' no microfone")
        self.btn_deesser.clicked.connect(self.alternar_deesser)

        self.vu_meter = QProgressBar()
        self.vu_meter.setObjectName("VuMeter")
        self.vu_meter.setRange(0, 100)
        self.vu_meter.setValue(0)
        self.vu_meter.setTextVisible(False)
        self.vu_meter.setFixedWidth(74)

        topo_mix.addWidget(lbl_t_mix)
        topo_mix.addStretch()
        topo_mix.addWidget(self.btn_deesser)
        topo_mix.addWidget(self.vu_meter)
        lay_mix.addLayout(topo_mix)

        for texto_ini, max_v, val_ini, attr_lbl, attr_sld, fn_cb in [
            ("Mic PC: 85%", 150, 85, "lbl_vol_mic_local", "slider_vol_mic_local", self._ajustar_vol_mic_local),
            ("Celulares: 85%", 150, 85, "lbl_vol_mic_wifi", "slider_vol_mic_wifi", self._ajustar_vol_mic_wifi),
            ("Base: 60%", 100, 60, "lbl_vol_base", "slider_vol_base", self._ajustar_vol_base),
            ("Voz Guia: 0%", 60, 0, "lbl_vol_guia", "slider_vol_guia", self._ajustar_vol_guia),
            ("Espaço: 25%", 100, 25, "lbl_fx", "slider_fx", self._ajustar_fx_vocais),
        ]:
            row = QHBoxLayout()
            lbl = QLabel(texto_ini)
            lbl.setFixedWidth(88)
            lbl.setStyleSheet("font-size: 11px; color: #9CA3AF;")
            setattr(self, attr_lbl, lbl)
            s = QSlider(Qt.Horizontal)
            s.setRange(0, max_v)
            s.setValue(val_ini)
            s.valueChanged.connect(fn_cb)
            setattr(self, attr_sld, s)
            row.addWidget(lbl)
            row.addWidget(s)
            lay_mix.addLayout(row)

        self.slider_vol_guia.setEnabled(False)

        lay_deck.addWidget(mod_autotune, stretch=1)
        lay_deck.addWidget(mod_pitch, stretch=1)
        lay_deck.addWidget(mod_mixer, stretch=1)
        col_palco.addWidget(self.deck_modulos)

        self.layout_corpo.addLayout(col_palco, stretch=3)

        # ==================== COLUNA DIREITA ====================
        self.painel_lateral = QFrame()
        self.painel_lateral.setObjectName("RackCard")
        self.painel_lateral.setFixedWidth(348)
        lay_lat = QVBoxLayout(self.painel_lateral)
        lay_lat.setContentsMargins(14, 14, 14, 14)
        lay_lat.setSpacing(10)

        card_jam = QFrame()
        card_jam.setObjectName("SubModule")
        lay_jam = QVBoxLayout(card_jam)
        lay_jam.setContentsMargins(10, 10, 10, 10)
        lay_jam.setSpacing(8)

        topo_jam = QHBoxLayout()
        lbl_jam_t = QLabel("SALA JAM")
        lbl_jam_t.setObjectName("ModuleTitle")

        self.lbl_jam_status = QLabel("● INICIANDO...")
        self.lbl_jam_status.setStyleSheet("color: #FBBF24; font-size: 10px; font-weight: 800;")

        self.lbl_host_pin = QLabel(f"PIN: {self.host_pin}")
        self.lbl_host_pin.setToolTip("PIN para controlar a Mesa Host pelo celular")
        self.lbl_host_pin.setStyleSheet(
            "background-color: #24173D; color: #E9D5FF; border: 1px solid #7C3AED; "
            "border-radius: 4px; padding: 1px 6px; font-family: 'Consolas', monospace; font-size: 10px; font-weight: 800;"
        )

        self.lbl_wifi_clientes = QLabel("0 online")
        self.lbl_wifi_clientes.setStyleSheet("color: #A78BFA; font-size: 11px; font-weight: bold;")

        topo_jam.addWidget(lbl_jam_t)
        topo_jam.addWidget(self.lbl_jam_status)
        topo_jam.addStretch()
        topo_jam.addWidget(self.lbl_host_pin)
        topo_jam.addWidget(self.lbl_wifi_clientes)
        lay_jam.addLayout(topo_jam)

        qr_e_mics = QHBoxLayout()
        qr_e_mics.setSpacing(10)

        box_qr = QVBoxLayout()
        lbl_qr = QLabel()
        lbl_qr.setAlignment(Qt.AlignCenter)
        lbl_qr.setPixmap(self._gerar_pixmap_qrcode(self.url_jam))
        lbl_url = QLabel(self.url_jam.replace("https://", ""))
        lbl_url.setAlignment(Qt.AlignCenter)
        lbl_url.setTextInteractionFlags(Qt.TextSelectableByMouse)
        lbl_url.setStyleSheet("color: #9CA3AF; font-family: 'Consolas', monospace; font-size: 10px;")
        box_qr.addWidget(lbl_qr)
        box_qr.addWidget(lbl_url)
        qr_e_mics.addLayout(box_qr)

        scroll_mics = QScrollArea()
        scroll_mics.setWidgetResizable(True)
        scroll_mics.setFixedHeight(126)
        scroll_mics.setStyleSheet("QScrollArea { border: 1px solid #232334; border-radius: 6px; background: #101017; }")
        self.container_mics_wifi = QWidget()
        self.container_mics_wifi.setStyleSheet("background: transparent;")
        self.lay_mics_wifi = QVBoxLayout(self.container_mics_wifi)
        self.lay_mics_wifi.setContentsMargins(6, 6, 6, 6)
        self.lay_mics_wifi.setSpacing(6)
        self.lay_mics_wifi.addStretch()
        scroll_mics.setWidget(self.container_mics_wifi)
        qr_e_mics.addWidget(scroll_mics, stretch=1)

        lay_jam.addLayout(qr_e_mics)
        lay_lat.addWidget(card_jam)

        header_fila = QHBoxLayout()
        self.lbl_titulo_fila = QLabel("FILA DE REPRODUÇÃO (0)")
        self.lbl_titulo_fila.setObjectName("ModuleTitle")

        self.btn_fila_justa = QPushButton("⚖ Fila Justa: ON")
        self.btn_fila_justa.setObjectName("BtnPreset")
        self.btn_fila_justa.setToolTip("Intercala cantores automaticamente (Round-Robin)")
        self.btn_fila_justa.clicked.connect(self.alternar_fila_justa)

        header_fila.addWidget(self.lbl_titulo_fila)
        header_fila.addStretch()
        header_fila.addWidget(self.btn_fila_justa)
        lay_lat.addLayout(header_fila)

        barra_fila = QHBoxLayout()
        barra_fila.setSpacing(4)

        btn_subir = QPushButton("↑")
        btn_subir.setObjectName("BtnPreset")
        btn_subir.clicked.connect(lambda: self.mover_item_fila(-1))

        btn_descer = QPushButton("↓")
        btn_descer.setObjectName("BtnPreset")
        btn_descer.clicked.connect(lambda: self.mover_item_fila(1))

        btn_tocar_agora = QPushButton("▶ Tocar")
        btn_tocar_agora.setObjectName("BtnPreset")
        btn_tocar_agora.clicked.connect(self.tocar_selecionada_agora)

        btn_remover = QPushButton("✕")
        btn_remover.setObjectName("BtnPreset")
        btn_remover.clicked.connect(self.remover_item_selecionado_fila)

        btn_limpar = QPushButton("Limpar")
        btn_limpar.setObjectName("BtnPreset")
        btn_limpar.clicked.connect(self.limpar_fila_completa)

        barra_fila.addWidget(btn_subir)
        barra_fila.addWidget(btn_descer)
        barra_fila.addWidget(btn_tocar_agora, stretch=1)
        barra_fila.addWidget(btn_remover)
        barra_fila.addWidget(btn_limpar)
        lay_lat.addLayout(barra_fila)

        self.lista_fila = QListWidget()
        self.lista_fila.itemDoubleClicked.connect(self.tocar_selecionada_agora)
        lay_lat.addWidget(self.lista_fila, stretch=2)

        header_rank = QHBoxLayout()
        lbl_rank_t = QLabel("🏆 RANKING DA NOITE")
        lbl_rank_t.setObjectName("ModuleTitle")
        btn_zerar_rank = QPushButton("Zerar")
        btn_zerar_rank.setObjectName("BtnPreset")
        btn_zerar_rank.clicked.connect(self._zerar_ranking)
        header_rank.addWidget(lbl_rank_t)
        header_rank.addStretch()
        header_rank.addWidget(btn_zerar_rank)
        lay_lat.addLayout(header_rank)

        self.lista_ranking = QListWidget()
        self.lista_ranking.setMaximumHeight(130)
        lay_lat.addWidget(self.lista_ranking, stretch=1)

        self.layout_corpo.addWidget(self.painel_lateral)
        layout_mestre.addWidget(corpo, stretch=1)

        self._renderizar_clientes_wifi()
        self._renderizar_ranking()

    # ================= RESET DO MOTOR DE ÁUDIO & LIMPEZA DE CACHE =================
    def reiniciar_motor_audio(self):
        if self.stream:
            try:
                self.stream.stop()
                self.stream.close()
            except Exception:
                pass
            self.stream = None
        self.deesser_lp_state = 0.0
        self.deesser_env = 0.0
        self.cadeia_pre_vocal.reset()
        self.cadeia_ambiencia.reset()
        if self.autotune is not None:
            try:
                self.autotune.reset()
            except Exception:
                pass
        self.iniciar_stream_audio()
        self.lbl_dispositivo_ativo.setText(self._texto_dispositivos_ativos())
        self.lbl_status.setText("Motor de áudio e VST3 reiniciados!")

    def limpar_cache_manual(self):
        pasta_cache = obter_pasta_cache()
        arquivos_em_uso = set()

        if self.faixa_atual:
            for k in ("video_path", "audio_path", "vocals_path"):
                if self.faixa_atual.get(k):
                    arquivos_em_uso.add(os.path.abspath(self.faixa_atual[k]))

        for item in self.fila:
            if item.get("em_cache"):
                for k in ("video_path", "audio_path", "vocals_path"):
                    if item.get(k):
                        arquivos_em_uso.add(os.path.abspath(item[k]))

        removidos = 0
        bytes_liberados = 0
        for nome in os.listdir(pasta_cache):
            caminho = os.path.abspath(os.path.join(pasta_cache, nome))
            if caminho in arquivos_em_uso:
                continue
            try:
                if os.path.isfile(caminho):
                    tam = os.path.getsize(caminho)
                    os.remove(caminho)
                    removidos += 1
                    bytes_liberados += tam
            except OSError:
                pass

        mb_liberados = bytes_liberados / (1024 * 1024)
        if removidos > 0:
            self.lbl_status.setText(f"Cache limpo: {removidos} arquivo(s) removido(s) ({mb_liberados:.1f} MB liberados)")
        else:
            self.lbl_status.setText("Cache já estava vazio (nenhum arquivo ocioso removido)")

    # ================= REAÇÕES AO VIVO NA TELA DO PALCO =================
    def _registrar_reacao_palco(self, emoji: str, peso: int, quem: str):
        if self.tocando and not self.exibindo_placar:
            self.saldo_reacoes_faixa = max(-5, min(10, self.saldo_reacoes_faixa + peso))
        x_aleatorio = float(np.random.uniform(0.12, 0.88))
        self.reacoes_flutuantes.append({
            "emoji": emoji,
            "quem": quem,
            "x_norm": x_aleatorio,
            "y_norm": 0.85,
            "vida": 1.0,
        })
        if len(self.reacoes_flutuantes) > 20:
            self.reacoes_flutuantes.pop(0)

    def _desenhar_reacoes_no_pixmap(self, pixmap: QPixmap) -> QPixmap:
        if not self.reacoes_flutuantes:
            return pixmap
        painter = QPainter(pixmap)
        painter.setRenderHint(QPainter.Antialiasing)
        w = pixmap.width()
        h = pixmap.height()

        fonte_emoji = QFont("Segoe UI Emoji", 26)
        fonte_nome = QFont("Segoe UI", 9, QFont.Bold)

        ativas = []
        for r in self.reacoes_flutuantes:
            r["y_norm"] -= 0.025
            r["vida"] -= 0.032
            if r["vida"] <= 0 or r["y_norm"] < 0.05:
                continue
            ativas.append(r)

            alpha = int(max(0, min(255, r["vida"] * 255)))
            px = int(r["x_norm"] * w)
            py = int(r["y_norm"] * h)

            painter.setOpacity(alpha / 255.0)
            painter.setFont(fonte_emoji)
            painter.drawText(px - 18, py, r["emoji"])

            painter.setFont(fonte_nome)
            painter.setPen(QColor(233, 213, 255, alpha))
            painter.drawText(px - 28, py + 16, r["quem"])

        self.reacoes_flutuantes = ativas
        painter.end()
        return pixmap

    # ================= PONTUAÇÃO MUSICAL CALIBRADA, DUETO & RANKING =================
    def _zerar_ranking(self):
        self.ranking_noite.clear()
        self._renderizar_ranking()

    def _renderizar_ranking(self):
        self.lista_ranking.clear()
        ordenado = self._obter_ranking_ordenado()
        if not ordenado:
            self.lista_ranking.addItem("Cante uma música até o fim para pontuar!")
            return
        medalhas = ["🥇", "🥈", "🥉"]
        for idx, item in enumerate(ordenado):
            pos = medalhas[idx] if idx < 3 else f"#{idx+1}"
            self.lista_ranking.addItem(
                f"{pos}  {item['nome']}  —  {item['melhor']} pts ({item['musicas']}x)"
            )

    def _calcular_e_exibir_pontuacao_final(self):
        if not self.faixa_atual or self.blocos_ativos_musica <= 0:
            self.tocar_proxima_da_fila()
            return

        cantor_principal = self.faixa_atual.get("quem", "Convidado")
        parceiro_dueto = self.faixa_atual.get("dueto_com", "").strip()
        label_exibicao = self.faixa_atual.get("cantores_label", cantor_principal)

        taxa_participacao = min(1.0, self.blocos_cantados_afinados / max(1.0, self.blocos_ativos_musica * 0.50))

        if self.blocos_cantados_afinados < 5 or taxa_participacao < 0.03:
            nota_final = int(round(max(10.0, taxa_participacao * 350.0)))
            pct_afinacao = 0
            pct_escala = 0
            pct_part = int(round(taxa_participacao * 100))
        else:
            precisao_media = self.soma_precisao_cents / max(1, self.blocos_cantados_afinados)
            taxa_na_escala = min(1.0, self.blocos_na_escala / max(1, self.blocos_cantados_afinados))

            nota_tecnica = (precisao_media * 0.50) + (taxa_na_escala * 0.50)
            fator_presenca = 0.50 + (0.50 * taxa_participacao)
            bonus_plateia = max(-5.0, min(8.0, self.saldo_reacoes_faixa * 1.0))
            nota_bruta = ((nota_tecnica * 100.0) * fator_presenca) + bonus_plateia
            nota_final = int(round(min(100.0, max(20.0, nota_bruta))))

            nota_final = int(round(min(100.0, max(35.0, nota_bruta))))
            pct_afinacao = int(round(min(100.0, precisao_media * 100)))
            pct_escala = int(round(min(100.0, taxa_na_escala * 100)))
            pct_part = int(round(min(100.0, taxa_participacao * 100)))

        participantes = [label_exibicao] if not parceiro_dueto else [label_exibicao, cantor_principal, parceiro_dueto]
        for nome_p in dict.fromkeys(participantes):
            reg = self.ranking_noite.get(nome_p, {"melhor": 0, "musicas": 0})
            reg["melhor"] = max(reg["melhor"], nota_final)
            reg["musicas"] += 1
            self.ranking_noite[nome_p] = reg
        self._renderizar_ranking()

        if nota_final >= 92:
            titulo_tier = "AFINAÇÃO DE ESTÚDIO! 🔥"
        elif nota_final >= 80:
            titulo_tier = "EXCELENTE PERFORMANCE! 🎤"
        elif nota_final >= 68:
            titulo_tier = "BOA APRESENTAÇÃO! 👏"
        elif nota_final >= 52:
            titulo_tier = "MANDOU BEM NO PALCO! 🎶"
        else:
            titulo_tier = "SOLTA MAIS A VOZ NA PRÓXIMA! 😅"

        bonus_txt = f"  •  Plateia: {self.saldo_reacoes_faixa:+d}" if self.saldo_reacoes_faixa != 0 else ""

        self.tocando = False
        self.box_teleprompter.setVisible(False)
        self.lbl_placar_cantor.setText(
            f"DUETO: {label_exibicao.upper()}" if parceiro_dueto else f"PERFORMANCE DE {label_exibicao.upper()}"
        )
        self.lbl_placar_nota.setText("0")
        self.lbl_placar_titulo.setText(titulo_tier)
        self.lbl_placar_detalhes.setText(
            f"Afinação: {pct_afinacao}%  •  No Tom: {pct_escala}%  •  Participação: {pct_part}%{bonus_txt}"
        )
        self.box_placar.setVisible(True)

        self.exibindo_placar = True
        self.nota_animada_alvo = nota_final
        self.nota_animada_atual = 0
        self.timer_placar.start(22)

    def _animar_placar_final(self):
        if self.nota_animada_atual < self.nota_animada_alvo:
            passo = max(1, (self.nota_animada_alvo - self.nota_animada_atual) // 5)
            self.nota_animada_atual = min(self.nota_animada_alvo, self.nota_animada_atual + passo)
            self.lbl_placar_nota.setText(str(self.nota_animada_atual))
        else:
            self.timer_placar.stop()
            QTimer.singleShot(4200, self._fechar_placar_e_avancar)

    def _fechar_placar_e_avancar(self):
        if not self.exibindo_placar:
            return
        self.exibindo_placar = False
        self.box_placar.setVisible(False)
        self.tocar_proxima_da_fila()

    # ================= TELEPROMPTER & SINCRONIA =================
    def alternar_exibicao_letra(self):
        self.letras_ativas = not self.letras_ativas
        self.btn_toggle_letra.setText("📝 Letra: ON" if self.letras_ativas else "📝 Letra: OFF")
        if not self.letras_ativas:
            self.box_teleprompter.setVisible(False)
        elif self.tocando and self.letras_atuais:
            self.box_teleprompter.setVisible(True)

    def ajustar_offset_letra(self, delta: float):
        self.offset_letra = round(max(-15.0, min(15.0, self.offset_letra + delta)), 1)
        sinal = "+" if self.offset_letra > 0 else ""
        self.lbl_offset_letra.setText(f"{sinal}{self.offset_letra:.1f}s")
        self.ultimo_indice_letra = -2

    def _atualizar_teleprompter(self, tempo_segundos: float):
        if not self.letras_ativas or not self.letras_atuais:
            self.verso_atual_str = ""
            self.verso_proximo_str = ""
            if self.box_teleprompter.isVisible():
                self.box_teleprompter.setVisible(False)
            return

        tempo_ajustado = tempo_segundos + self.offset_letra
        idx_encontrado = -1
        for i, (t_verso, _) in enumerate(self.letras_atuais):
            if tempo_ajustado >= t_verso:
                idx_encontrado = i
            else:
                break

        if idx_encontrado == self.ultimo_indice_letra:
            return
        self.ultimo_indice_letra = idx_encontrado

        if idx_encontrado < 0:
            primeira = self.letras_atuais[0][1] if self.letras_atuais else ""
            self.verso_atual_str = "♪  Preparando...  ♪"
            self.verso_proximo_str = primeira
        else:
            atual = self.letras_atuais[idx_encontrado][1]
            proxima = self.letras_atuais[idx_encontrado + 1][1] if (idx_encontrado + 1) < len(self.letras_atuais) else "♪  Fim  ♪"
            self.verso_atual_str = atual
            self.verso_proximo_str = proxima

        self.lbl_letra_atual.setText(self.verso_atual_str)
        self.lbl_letra_proxima.setText(self.verso_proximo_str)

        if not self.box_teleprompter.isVisible():
            self.box_teleprompter.setVisible(True)

    # ================= MIXER INDIVIDUAL DOS CELULARES =================
    def _renderizar_clientes_wifi(self):
        while self.lay_mics_wifi.count():
            child = self.lay_mics_wifi.takeAt(0)
            if child.widget():
                child.widget().deleteLater()

        with self.lock_clientes_wifi:
            snapshot = [
                (cid, info["nome"], info["vol"], info["muted"], info.get("auto_muted", False))
                for cid, info in self.clientes_wifi.items()
            ]

        self.lbl_wifi_clientes.setText(f"{len(snapshot)} online")

        if not snapshot:
            lbl_vazio = QLabel("Escaneie o QR Code\npara conectar seu\ncelular como mic")
            lbl_vazio.setAlignment(Qt.AlignCenter)
            lbl_vazio.setStyleSheet("color: #6B7280; font-size: 11px;")
            self.lay_mics_wifi.addStretch()
            self.lay_mics_wifi.addWidget(lbl_vazio)
            self.lay_mics_wifi.addStretch()
            return

        for cid, nome, vol, muted, auto_muted in snapshot:
            card = QFrame()
            card.setStyleSheet("background-color: #171722; border: 1px solid #28283B; border-radius: 6px;")
            lay_c = QVBoxLayout(card)
            lay_c.setContentsMargins(6, 5, 6, 5)
            lay_c.setSpacing(3)

            topo = QHBoxLayout()
            sufixo_mute = " (Auto)" if auto_muted else ""
            lbl_nome = QLabel(f"🎤 {nome}{sufixo_mute}")
            lbl_nome.setStyleSheet("color: #E9D5FF; font-size: 11px; font-weight: bold; border: none;")

            btn_mute = QPushButton("Mudo" if muted else "ON")
            btn_mute.setFixedSize(40, 18)
            btn_mute.setStyleSheet(
                "background-color: #7F1D1D; color: #FCA5A5; border: none; border-radius: 4px; font-size: 9px; padding: 0;"
                if muted else
                "background-color: #24173D; color: #C4B5FD; border: 1px solid #6D28D9; border-radius: 4px; font-size: 9px; padding: 0;"
            )
            btn_mute.clicked.connect(lambda checked=False, c=cid: self._alternar_mute_cliente(c))

            topo.addWidget(lbl_nome)
            topo.addStretch()
            topo.addWidget(btn_mute)
            lay_c.addLayout(topo)

            slider = QSlider(Qt.Horizontal)
            slider.setRange(0, 150)
            slider.setValue(int(vol * 100))
            slider.setFixedHeight(14)
            slider.valueChanged.connect(lambda v, c=cid: self._alterar_vol_cliente(c, v))
            lay_c.addWidget(slider)

            self.lay_mics_wifi.addWidget(card)

        self.lay_mics_wifi.addStretch()

    def _alterar_vol_cliente(self, cid: str, valor: int):
        with self.lock_clientes_wifi:
            if cid in self.clientes_wifi:
                self.clientes_wifi[cid]["vol"] = valor / 100.0

    def _alternar_mute_cliente(self, cid: str):
        with self.lock_clientes_wifi:
            if cid in self.clientes_wifi:
                novo_estado = not self.clientes_wifi[cid]["muted"]
                self.clientes_wifi[cid]["muted"] = novo_estado
                self.clientes_wifi[cid]["auto_muted"] = False
                if not novo_estado:
                    self.clientes_wifi[cid]["ultimo_som"] = time.monotonic()
        self._renderizar_clientes_wifi()

    # ================= MODO PALCO & ATALHOS =================
    def eventFilter(self, obj, event):
        if obj == self.lbl_video and event.type() == QEvent.MouseButtonDblClick:
            self.alternar_modo_palco()
            return True
        return super().eventFilter(obj, event)

    def alternar_modo_palco(self):
        self.modo_palco_ativo = not self.modo_palco_ativo
        ocultar = self.modo_palco_ativo
        self.top_bar.setVisible(not ocultar)
        self.barra_telemetria.setVisible(not ocultar)
        self.rack_transporte.setVisible(not ocultar)
        self.deck_modulos.setVisible(not ocultar)
        self.painel_lateral.setVisible(not ocultar)

        if ocultar:
            self.layout_corpo.setContentsMargins(0, 0, 0, 0)
            self.showFullScreen()
        else:
            self.layout_corpo.setContentsMargins(18, 16, 18, 18)
            self.showNormal()

    def keyPressEvent(self, event):
        if self.input_musica.hasFocus():
            super().keyPressEvent(event)
            return
        tecla = event.key()
        if tecla == Qt.Key_Space:
            self.alternar_pause()
        elif tecla == Qt.Key_Right:
            self._pular_segundos(5)
        elif tecla == Qt.Key_Left:
            self._pular_segundos(-5)
        elif tecla == Qt.Key_F11:
            self.alternar_modo_palco()
        elif tecla == Qt.Key_Escape and self.modo_palco_ativo:
            self.alternar_modo_palco()
        else:
            super().keyPressEvent(event)

    def _pular_segundos(self, delta_seg: int):
        if not self.tocando or self.instrumental is None:
            return
        nova_pos = self.posicao_atual + int(delta_seg * self.sample_rate)
        self.posicao_atual = max(0, min(self.total_amostras - 1, nova_pos))
        self.ultimo_indice_letra = -2
        if self.cap:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, int((self.posicao_atual / self.sample_rate) * self.fps))

    # ================= DISPOSITIVOS & MAPEAMENTO DINÂMICO VST3 =================
    def _texto_dispositivos_ativos(self):
        lat_hw_ms = (self.block_size / max(1, self.sample_rate)) * 1000.0
        lat_vst_ms = 0.0
        if self.autotune is not None:
            lat_vst_smp = int(getattr(self.autotune, "reported_latency_samples", 0))
            lat_vst_ms = (lat_vst_smp / max(1, self.sample_rate)) * 1000.0
        lat_total = lat_hw_ms + lat_vst_ms

        if not self.device_ids:
            return f"Áudio: Sistema ({self.block_size} smp • ~{lat_total:.1f}ms)"
        disps = sd.query_devices()
        return (
            f"IN: {disps[self.device_ids[0]]['name'][:16]} | "
            f"OUT: {disps[self.device_ids[1]]['name'][:16]} ({self.block_size} smp • ~{lat_total:.1f}ms)"
        )

    def abrir_config_audio(self):
        dialogo = DialogoConfigAudio(self.api_atual, self.device_ids, self.sample_rate, self.block_size, self)
        if dialogo.exec() == QDialog.Accepted and dialogo.resultado_config:
            cfg = dialogo.resultado_config
            self.api_atual = cfg["api_idx"]
            self.device_ids = cfg["device_ids"]
            self.device_channels = cfg["channels"]
            self.sample_rate = cfg["sample_rate"]
            self.block_size = cfg["block_size"]

            try:
                self.reiniciar_motor_audio()
                self.lbl_status.setText(f"Áudio ({self.block_size} smp): {cfg['in_nome']} -> {cfg['out_nome']}")
            except Exception as e:
                self.lbl_status.setText(f"Erro ao abrir dispositivo: {str(e)}")

    def alternar_deesser(self):
        self.deesser_ativo = not self.deesser_ativo
        self.deesser_lp_state = 0.0
        self.deesser_env = 0.0
        self.btn_deesser.setText("De-Ess: ON" if self.deesser_ativo else "De-Ess: OFF")

    def _set_vst_param(self, candidatos: list[str], valor_float: float, valor_bool: bool | None = None):
        if self.autotune is None:
            return False
        params = self.autotune.parameters
        for nome in candidatos:
            if nome in params:
                try:
                    if valor_bool is not None and isinstance(getattr(self.autotune, nome), bool):
                        setattr(self.autotune, nome, valor_bool)
                    else:
                        setattr(self.autotune, nome, valor_float)
                    return True
                except Exception:
                    pass
        return False

    def atualizar_intensidade_autotune(self, valor: int):
        if valor == 0 or self.autotune is None:
            self.autotune_ativo = False
            if hasattr(self, "lbl_autotune_val"):
                self.lbl_autotune_val.setText("0% • MIC LIMPO" if self.autotune else "SEM VST3")
            return

        self.autotune_ativo = True
        norm = valor / 100.0

        if self.vst_tipo == "mautopitch":
            self._set_vst_param(["depth_automatic_tuning"], float(valor))
            self._set_vst_param(["speed_automatic_tuning"], float(valor))
        elif self.vst_tipo == "graillon":
            self._set_vst_param(
                ["pitch_correction_amount", "correction_amount", "enable_pitch_correction", "correction"],
                float(valor)
            )
            smooth_ms = max(0.0, (1.0 - norm) * 80.0)
            self._set_vst_param(
                ["pitch_correction_smooth", "correction_smooth", "smooth", "inertia"],
                float(smooth_ms)
            )
        elif self.vst_tipo == "gsnap":
            self._set_vst_param(["amount", "correction_amount"], float(valor))
            speed_val = max(1.0, (1.0 - norm) * 60.0)
            self._set_vst_param(["speed", "attack"], float(speed_val))
        else:
            self._set_vst_param(["amount", "depth", "mix", "pitch_correction_amount"], float(valor))

        if hasattr(self, "lbl_autotune_val"):
            estilo = "TRAVIS" if valor >= 80 else ("MÉDIO" if valor >= 40 else "SUTIL")
            self.lbl_autotune_val.setText(f"{valor}% • {estilo}")

    def _ajustar_vol_mic_local(self, valor: int):
        self.volume_mic_local = valor / 100.0
        self.lbl_vol_mic_local.setText(f"Mic PC: {valor}%")

    def _ajustar_vol_mic_wifi(self, valor: int):
        self.volume_mic_wifi_master = valor / 100.0
        self.lbl_vol_mic_wifi.setText(f"Celulares: {valor}%")

    def _ajustar_vol_base(self, valor: int):
        self.volume_base = valor / 100.0
        self.lbl_vol_base.setText(f"Base: {valor}%")

    def _ajustar_vol_guia(self, valor: int):
        self.volume_guia_vocal = valor / 100.0
        self.lbl_vol_guia.setText(f"Voz Guia: {valor}%")

    def _ajustar_fx_vocais(self, valor: int):
        self.ambiencia_ativa = valor > 0
        fator = valor / 100.0
        self.reverb.wet_level = fator * 0.55
        self.delay.mix = fator * 0.40
        self.lbl_fx.setText(f"Espaço: {valor}%")

    def aplicar_escala_no_vst(self, key: int, mode: int):
        self.combo_nota_escala.blockSignals(True)
        self.combo_modo_escala.blockSignals(True)
        self.combo_nota_escala.setCurrentIndex(key)
        idx_modo = self.combo_modo_escala.findData(mode)
        if idx_modo >= 0:
            self.combo_modo_escala.setCurrentIndex(idx_modo)
        self.combo_nota_escala.blockSignals(False)
        self.combo_modo_escala.blockSignals(False)

        if mode == 2:
            notas_permitidas = set(range(12))
        else:
            intervalos = [0, 2, 4, 5, 7, 9, 11] if mode == 1 else [0, 2, 3, 5, 7, 8, 10]
            notas_permitidas = {(key + intervalo) % 12 for intervalo in intervalos}

        self.notas_escala_atual = notas_permitidas

        if self.autotune is not None:
            for indice, nome_nota in enumerate(NOTAS):
                ativo = indice in notas_permitidas
                candidatos_nota = [
                    nome_nota,
                    f"note_{nome_nota}",
                    f"snap_{nome_nota}",
                    f"scale_{nome_nota}",
                    nome_nota.replace("_sharp", "s"),
                    f"note_{nome_nota.replace('_sharp', 's')}",
                ]
                self._set_vst_param(candidatos_nota, 1.0 if ativo else 0.0, valor_bool=ativo)

    def _ao_mudar_escala_manual(self):
        nova_key = self.combo_nota_escala.currentData()
        novo_mode = self.combo_modo_escala.currentData()
        self.tom_base_key = (nova_key - self.semitons_ajuste) % 12
        self.tom_base_mode = novo_mode
        self.aplicar_escala_no_vst(nova_key, novo_mode)

    # ================= BUSCA, CACHE INTELIGENTE & DOWNLOAD =================
    def pesquisar_opcoes_musica(self):
        query = self.input_musica.text().strip()
        if not query:
            return
        usar_ia_vocal = self.combo_modo_busca.currentData()
        self.btn_buscar.setEnabled(False)
        self.btn_buscar.setText("Buscando...")
        self.sinal_status.emit(f"Pesquisando '{query}' no YouTube...")
        threading.Thread(target=self._buscar_lista_youtube, args=(query, usar_ia_vocal), daemon=True).start()

    def _buscar_lista_youtube(self, query: str, usar_ia_vocal: bool):
        try:
            import yt_dlp
            opcoes = obter_opcoes_base_ytdlp()
            opcoes['extract_flat'] = True
            termo_busca = query if usar_ia_vocal else f"{query} karaoke"
            try:
                with yt_dlp.YoutubeDL(opcoes) as ydl:
                    info = ydl.extract_info(f"ytsearch8:{termo_busca}", download=False)
            except Exception:
                opcoes_fb = dict(opcoes)
                opcoes_fb.pop('cookiesfrombrowser', None)
                with yt_dlp.YoutubeDL(opcoes_fb) as ydl:
                    info = ydl.extract_info(f"ytsearch8:{termo_busca}", download=False)
            entradas = [e for e in info.get('entries', []) if e]
            self.sinal_resultados_busca.emit(entradas, usar_ia_vocal)
        except Exception as e:
            traceback.print_exc()
            self.sinal_status.emit(f"Erro na busca: {str(e)}")
            self.sinal_resultados_busca.emit([], usar_ia_vocal)

    def _exibir_opcoes_busca(self, resultados: list, usar_ia_vocal: bool):
        self.btn_buscar.setEnabled(True)
        self.btn_buscar.setText("Buscar Faixa")
        if not resultados:
            self.lbl_status.setText("Nenhum resultado encontrado.")
            return
        dialogo = DialogoEscolhaVideo(resultados, usar_ia_vocal, self)
        if dialogo.exec() == QDialog.Accepted and dialogo.escolhido:
            escolhido = dialogo.escolhido
            self.input_musica.clear()
            url = escolhido.get("url") or f"https://www.youtube.com/watch?v={escolhido['id']}"
            self._enfileirar_video_escolhido(
                escolhido["title"], url, usar_ia_vocal, "Palco (PC)", dialogo.dueto_com
            )

    def _enfileirar_video_escolhido(self, titulo: str, url: str, usar_ia_vocal: bool, quem: str = "Convidado", dueto_com: str = ""):
        pasta_base = obter_pasta_base()
        self.contador_arquivos += 1
        prefixo = os.path.join(pasta_base, f"faixa_{self.contador_arquivos}")
        dueto_limpo = (dueto_com or "").strip()[:20]
        cantores_label = f"{quem} + {dueto_limpo}" if dueto_limpo else quem

        item_fila = {
            "id": self.contador_arquivos,
            "url": url,
            "titulo": titulo,
            "quem": quem,
            "dueto_com": dueto_limpo,
            "cantores_label": cantores_label,
            "usar_ia_vocal": usar_ia_vocal,
            "etapa": "NA FILA",
            "pronto": False,
            "erro": False,
            "cancelado": False,
            "em_cache": False,
            "prefixo": prefixo,
            "video_path": f"{prefixo}.mp4",
            "audio_path": f"{prefixo}.wav",
            "vocals_path": f"{prefixo}_vocals.wav",
            "tem_voz_guia": False,
            "demucs_dir": os.path.join(pasta_base, f"temp_demucs_{self.contador_arquivos}"),
            "letras": [],
            "key": 0,
            "mode": 1
        }
        self.fila.append(item_fila)
        if self.fila_justa_ativa:
            self.fila = intercalar_fila_justa(self.fila)
        self._renderizar_fila()
        if not self.tocando and not self.exibindo_placar:
            self.lbl_status.setText(f"Preparando '{titulo}' ({cantores_label})...")
        threading.Thread(target=self._baixar_e_preparar_item, args=(item_fila,), daemon=True).start()

    def _baixar_e_preparar_item(self, item: dict):
        chave_cache = gerar_chave_cache(item["url"], item["usar_ia_vocal"])
        pasta_cache = obter_pasta_cache()
        meta_cache_path = os.path.join(pasta_cache, f"{chave_cache}.json")
        video_cache_path = os.path.join(pasta_cache, f"{chave_cache}.mp4")
        audio_cache_path = os.path.join(pasta_cache, f"{chave_cache}.wav")
        vocals_cache_path = os.path.join(pasta_cache, f"{chave_cache}_vocals.wav")

        cache_completo = (
            os.path.exists(meta_cache_path)
            and os.path.exists(video_cache_path)
            and os.path.exists(audio_cache_path)
            and (not item["usar_ia_vocal"] or os.path.exists(vocals_cache_path))
        )

        if cache_completo:
            try:
                with open(meta_cache_path, "r", encoding="utf-8") as f:
                    meta = json.load(f)
                os.utime(meta_cache_path, None)
                item["video_path"] = video_cache_path
                item["audio_path"] = audio_cache_path
                if os.path.exists(vocals_cache_path):
                    item["vocals_path"] = vocals_cache_path
                    item["tem_voz_guia"] = True
                item["letras"] = [(float(t), str(v)) for t, v in meta.get("letras", [])]
                item["key"] = int(meta.get("key", 0))
                item["mode"] = int(meta.get("mode", 1))
                item["em_cache"] = True
                item["pronto"] = True
                item["etapa"] = "PRONTA (CACHE)"
                self.sinal_atualizar_fila.emit()
                if not self.tocando and not self.exibindo_placar and self.fila and self.fila[0]["id"] == item["id"]:
                    self.sinal_iniciar_faixa.emit(item)
                return
            except Exception:
                pass

        with self.semaforo_preparo:
            if item["cancelado"]:
                return
            try:
                import yt_dlp
                import librosa
                import syncedlyrics

                garantir_ffmpeg()

                item["etapa"] = "BAIXANDO"
                self.sinal_atualizar_fila.emit()

                opcoes = obter_opcoes_base_ytdlp()
                opcoes.update({
                    'format': 'bestvideo[height<=720]+bestaudio/best[height<=720]/best',
                    'merge_output_format': 'mp4',
                    'outtmpl': f"{item['prefixo']}.%(ext)s",
                    'retries': 5,
                    'fragment_retries': 5,
                    'socket_timeout': 20,
                    'concurrent_fragment_downloads': 2,
                })
                clientes_tentativa = [
                    None,
                    {'youtube': {'player_client': ['android_vr']}},
                    {'youtube': {'player_client': ['tv_embedded']}},
                ]
                ultimo_erro = None
                for args_extrator in clientes_tentativa:
                    try:
                        opcoes_tentativa = dict(opcoes)
                        if args_extrator is not None:
                            opcoes_tentativa['extractor_args'] = args_extrator
                            opcoes_tentativa['format'] = 'best[height<=720]/best'
                        with yt_dlp.YoutubeDL(opcoes_tentativa) as ydl:
                            ydl.download([item["url"]])
                        ultimo_erro = None
                        break
                    except Exception as e_dl:
                        ultimo_erro = e_dl
                        time.sleep(1.5)

                if ultimo_erro is not None:
                    raise ultimo_erro

                candidatos = [
                    f for f in glob.glob(f"{item['prefixo']}.*")
                    if not f.endswith((".wav", ".part", ".ytdl"))
                ]
                if not candidatos:
                    raise FileNotFoundError("Arquivo de vídeo não encontrado após o download.")
                item["video_path"] = candidatos[0]

                flags_baixa_prioridade = 0x00004000 | 0x08000000 if os.name == "nt" else 0

                res_ff = subprocess.run(
                    [
                        "ffmpeg", "-y", "-i", item["video_path"],
                        "-vn", "-acodec", "pcm_s16le", "-ar", str(self.sample_rate), "-ac", "2",
                        item["audio_path"]
                    ],
                    stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                    creationflags=flags_baixa_prioridade
                )
                if res_ff.returncode != 0 or not os.path.exists(item["audio_path"]):
                    raise RuntimeError("Falha ao extrair faixa de áudio com FFmpeg.")

                if item["usar_ia_vocal"]:
                    import demucs.separate
                    item["etapa"] = "IA: ISOLANDO VOZ"
                    self.sinal_atualizar_fila.emit()
                    if not self.tocando:
                        self.sinal_status.emit(f"IA Demucs separando instrumental + voz guia de '{item['titulo']}'...")

                    nucleos_ia = str(max(1, (os.cpu_count() or 4) // 2))
                    os.environ["OMP_NUM_THREADS"] = nucleos_ia
                    os.environ["MKL_NUM_THREADS"] = nucleos_ia

                    try:
                        demucs.separate.main([
                            "--two-stems=vocals",
                            "-n", "htdemucs",
                            "-j", nucleos_ia,
                            item["audio_path"],
                            "-o", item["demucs_dir"]
                        ])
                    except SystemExit as se:
                        if se.code not in (0, None):
                            raise RuntimeError(f"Demucs encerrou com código {se.code}")

                    nome_base = os.path.splitext(os.path.basename(item["audio_path"]))[0]
                    pasta_stems = os.path.join(item["demucs_dir"], "htdemucs", nome_base)
                    caminho_ia = os.path.join(pasta_stems, "no_vocals.wav")
                    caminho_vocals = os.path.join(pasta_stems, "vocals.wav")

                    if os.path.exists(caminho_ia):
                        shutil.move(caminho_ia, item["audio_path"])
                    else:
                        raise FileNotFoundError("Saída instrumental do Demucs não foi gerada.")

                    if os.path.exists(caminho_vocals):
                        shutil.move(caminho_vocals, item["vocals_path"])
                        item["tem_voz_guia"] = True

                    remover_caminho_seguro(item["demucs_dir"])

                item["etapa"] = "BUSCANDO LETRA"
                self.sinal_atualizar_fila.emit()
                try:
                    termo_letra = limpar_titulo_para_letra(item["titulo"])
                    lrc_raw = syncedlyrics.search(termo_letra)
                    item["letras"] = parsear_lrc(lrc_raw)
                except Exception:
                    item["letras"] = []

                item["etapa"] = "ANALISANDO TOM"
                self.sinal_atualizar_fila.emit()

                y_analise, sr_analise = librosa.load(item["audio_path"], duration=45, offset=15)
                if len(y_analise) == 0:
                    y_analise, sr_analise = librosa.load(item["audio_path"], duration=30)

                chroma = librosa.feature.chroma_cqt(y=y_analise, sr=sr_analise)
                soma_notas = np.sum(chroma, axis=1)

                melhor_corr, melhor_key, melhor_mode = -1, 0, 1
                for i in range(12):
                    c_maior = np.corrcoef(soma_notas, np.roll(PERFIL_MAIOR, i))[0, 1]
                    if c_maior > melhor_corr:
                        melhor_corr, melhor_key, melhor_mode = c_maior, i, 1
                    c_menor = np.corrcoef(soma_notas, np.roll(PERFIL_MENOR, i))[0, 1]
                    if c_menor > melhor_corr:
                        melhor_corr, melhor_key, melhor_mode = c_menor, i, 0

                if item["cancelado"]:
                    for f in glob.glob(f"{item['prefixo']}*"):
                        remover_caminho_seguro(f)
                    return

                item["key"] = melhor_key
                item["mode"] = melhor_mode

                try:
                    shutil.copy2(item["video_path"], video_cache_path)
                    shutil.copy2(item["audio_path"], audio_cache_path)
                    if item["tem_voz_guia"] and os.path.exists(item["vocals_path"]):
                        shutil.copy2(item["vocals_path"], vocals_cache_path)
                    with open(meta_cache_path, "w", encoding="utf-8") as f:
                        json.dump({
                            "titulo": item["titulo"],
                            "key": melhor_key,
                            "mode": melhor_mode,
                            "letras": item["letras"],
                        }, f, ensure_ascii=False)
                    limpar_cache_excedente(MAX_ITENS_CACHE)
                except Exception:
                    pass

                item["pronto"] = True
                item["etapa"] = "PRONTA"
                self.sinal_atualizar_fila.emit()

                if not self.tocando and not self.exibindo_placar and self.fila and self.fila[0]["id"] == item["id"]:
                    self.sinal_iniciar_faixa.emit(item)

            except Exception as e:
                traceback.print_exc()
                for f in glob.glob(f"{item.get('prefixo', 'nada')}*"):
                    remover_caminho_seguro(f)
                remover_caminho_seguro(item["demucs_dir"])
                motivo = str(e).splitlines()[0][:45] if str(e) else "Falha no preparo"
                item["titulo"] = f"{item['titulo']} ({motivo})"
                item["erro"] = True
                item["etapa"] = "ERRO"
                self.sinal_atualizar_fila.emit()
                self.sinal_status.emit(f"Erro ao preparar faixa: {motivo}")

    # ================= TRANSPOSIÇÃO DE TOM (BASE + VOZ GUIA) =================
    def alterar_tom_manual(self, delta: int):
        if self.instrumental_original is None:
            return
        novo_tom = max(-6, min(6, self.semitons_ajuste + delta))
        if novo_tom == self.semitons_ajuste:
            return
        self.semitons_ajuste = novo_tom
        self.btn_tom_menos.setEnabled(False)
        self.btn_tom_mais.setEnabled(False)
        self.lbl_semitons_badge.setText("...")
        nova_key = (self.tom_base_key + self.semitons_ajuste) % 12
        self.aplicar_escala_no_vst(nova_key, self.tom_base_mode)
        threading.Thread(target=self._processar_pitch_shift, args=(novo_tom,), daemon=True).start()

    def _processar_pitch_shift(self, semitons: int):
        import librosa
        if semitons == 0:
            novo_audio = self.instrumental_original.copy()
            nova_guia = self.guia_vocal_original.copy() if self.guia_vocal_original is not None else None
        else:
            esq = librosa.effects.pitch_shift(self.instrumental_original[:, 0], sr=self.sample_rate, n_steps=semitons)
            dir_ = librosa.effects.pitch_shift(self.instrumental_original[:, 1], sr=self.sample_rate, n_steps=semitons)
            novo_audio = np.column_stack((esq, dir_)).astype(np.float32)

            if self.guia_vocal_original is not None:
                g_esq = librosa.effects.pitch_shift(self.guia_vocal_original[:, 0], sr=self.sample_rate, n_steps=semitons)
                g_dir = librosa.effects.pitch_shift(self.guia_vocal_original[:, 1], sr=self.sample_rate, n_steps=semitons)
                nova_guia = np.column_stack((g_esq, g_dir)).astype(np.float32)
            else:
                nova_guia = None

        self.instrumental = novo_audio
        self.guia_vocal = nova_guia
        sinal = "+" if semitons > 0 else ""
        self.sinal_tom_alterado.emit(f"{sinal}{semitons} st")

    def _ao_concluir_pitch_shift(self, texto_st: str):
        self.lbl_semitons_badge.setText(texto_st)
        self.btn_tom_menos.setEnabled(True)
        self.btn_tom_mais.setEnabled(True)

    # ================= GERENCIAMENTO AVANÇADO DA FILA & ROUND-ROBIN =================
    def alternar_fila_justa(self):
        self.fila_justa_ativa = not self.fila_justa_ativa
        self.btn_fila_justa.setText("⚖ Fila Justa: ON" if self.fila_justa_ativa else "⚖ Fila Justa: OFF")
        if self.fila_justa_ativa and len(self.fila) > 2:
            self.fila = intercalar_fila_justa(self.fila)
            self._renderizar_fila()

    def mover_item_fila(self, direcao: int):
        idx = self.lista_fila.currentRow()
        novo_idx = idx + direcao
        if 0 <= idx < len(self.fila) and 0 <= novo_idx < len(self.fila):
            self.fila[idx], self.fila[novo_idx] = self.fila[novo_idx], self.fila[idx]
            self._renderizar_fila()
            self.lista_fila.setCurrentRow(novo_idx)

    def tocar_selecionada_agora(self):
        idx = self.lista_fila.currentRow()
        if not (0 <= idx < len(self.fila)):
            return
        item = self.fila[idx]
        if not item["pronto"]:
            self.lbl_status.setText(f"Aguarde '{item['titulo']}' terminar de preparar ({item['etapa']})...")
            return

        self.exibindo_placar = False
        self.box_placar.setVisible(False)
        self.tocando = False
        if self.cap:
            self.cap.release()
            self.cap = None
        if self.faixa_atual and not self.faixa_atual.get("em_cache"):
            for f in glob.glob(f"{self.faixa_atual.get('prefixo', 'nada')}*"):
                remover_caminho_seguro(f)
            remover_caminho_seguro(self.faixa_atual["demucs_dir"])
        self.faixa_atual = None

        self._carregar_faixa_na_tela(item)

    def remover_item_selecionado_fila(self):
        idx = self.lista_fila.currentRow()
        if 0 <= idx < len(self.fila):
            item = self.fila.pop(idx)
            item["cancelado"] = True
            if not item.get("em_cache"):
                for f in glob.glob(f"{item.get('prefixo', 'nada')}*"):
                    remover_caminho_seguro(f)
                remover_caminho_seguro(item["demucs_dir"])
            self._renderizar_fila()
            if self.fila:
                self.lista_fila.setCurrentRow(min(idx, len(self.fila) - 1))

    def limpar_fila_completa(self):
        for item in self.fila:
            item["cancelado"] = True
            if not item.get("em_cache"):
                for f in glob.glob(f"{item.get('prefixo', 'nada')}*"):
                    remover_caminho_seguro(f)
                remover_caminho_seguro(item["demucs_dir"])
        self.fila.clear()
        self._renderizar_fila()

    def _renderizar_fila(self):
        linha_selecionada = self.lista_fila.currentRow()
        self.lista_fila.clear()
        self.lbl_titulo_fila.setText(f"FILA DE REPRODUÇÃO ({len(self.fila)})")
        for idx, item in enumerate(self.fila, start=1):
            badge_ia = " • IA" if item["usar_ia_vocal"] else ""
            badge_lrc = " • LRC" if item.get("letras") else ""
            icone_cantor = "🤝" if item.get("dueto_com") else "👤"
            self.lista_fila.addItem(
                f"#{idx}  [{item['etapa']}{badge_ia}{badge_lrc}]  {icone_cantor} {item['cantores_label']}\n{item['titulo']}"
            )
        if 0 <= linha_selecionada < len(self.fila):
            self.lista_fila.setCurrentRow(linha_selecionada)

    # ================= REPRODUÇÃO & ÁUDIO EM TEMPO REAL =================
    def _carregar_faixa_na_tela(self, item: dict):
        import librosa
        if item in self.fila:
            self.fila.remove(item)
        self.faixa_atual = item
        self._renderizar_fila()

        self.exibindo_placar = False
        self.box_placar.setVisible(False)
        self.sinal_status.emit(f"Carregando: {item['titulo']}...")
        inst, _ = librosa.load(item["audio_path"], sr=self.sample_rate, mono=False)
        if not item.get("em_cache"):
            remover_caminho_seguro(item["audio_path"])

        if inst.ndim == 1:
            inst = np.vstack([inst, inst])

        self.instrumental_original = inst.T.astype(np.float32)
        self.instrumental = self.instrumental_original.copy()
        self.total_amostras = len(self.instrumental)

        self.guia_vocal_original = None
        self.guia_vocal = None
        if item.get("tem_voz_guia") and os.path.exists(item.get("vocals_path", "")):
            try:
                guia, _ = librosa.load(item["vocals_path"], sr=self.sample_rate, mono=False)
                if not item.get("em_cache"):
                    remover_caminho_seguro(item["vocals_path"])
                if guia.ndim == 1:
                    guia = np.vstack([guia, guia])
                guia_t = guia.T.astype(np.float32)
                if len(guia_t) >= self.total_amostras:
                    guia_t = guia_t[:self.total_amostras]
                else:
                    pad = np.zeros((self.total_amostras - len(guia_t), 2), dtype=np.float32)
                    guia_t = np.vstack([guia_t, pad])
                self.guia_vocal_original = guia_t
                self.guia_vocal = self.guia_vocal_original.copy()
            except Exception:
                self.guia_vocal_original = None
                self.guia_vocal = None

        self.slider_vol_guia.setEnabled(self.guia_vocal is not None)
        if self.guia_vocal is None:
            self.slider_vol_guia.setValue(0)

        self.posicao_atual = 0
        self.pausado = False
        self.btn_play_pause.setText("⏸ Pausar")

        self.buf_pitch.fill(0.0)
        self.ultimo_rms_voz = 0.0
        self.ultimo_rms_base = 0.0
        self.blocos_ativos_musica = 0
        self.blocos_cantados_afinados = 0
        self.soma_precisao_cents = 0.0
        self.blocos_na_escala = 0.0
        self.saldo_reacoes_faixa = 0
        self.reacoes_flutuantes.clear()

        self.letras_atuais = item.get("letras", [])
        self.offset_letra = 0.0
        self.lbl_offset_letra.setText("0.0s")
        self.ultimo_indice_letra = -2
        self.verso_atual_str = ""
        self.verso_proximo_str = ""
        self.box_teleprompter.setVisible(bool(self.letras_ativas and self.letras_atuais))

        self.tom_base_key = item["key"]
        self.tom_base_mode = item["mode"]
        self.semitons_ajuste = 0
        self.lbl_semitons_badge.setText("0 st")
        self.aplicar_escala_no_vst(self.tom_base_key, self.tom_base_mode)

        if self.cap:
            self.cap.release()
        self.cap = cv2.VideoCapture(item["video_path"])
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 30.0

        duracao_seg = int(self.total_amostras / self.sample_rate)
        self.slider_progresso.setRange(0, duracao_seg)
        self.lbl_tempo_total.setText(f"{duracao_seg // 60:02d}:{duracao_seg % 60:02d}")

        tag_ia = " [IA + Guia]" if self.guia_vocal is not None else (" [IA]" if item["usar_ia_vocal"] else "")
        tag_cache = " [CACHE]" if item.get("em_cache") else ""
        prefixo_cantor = "Dueto" if item.get("dueto_com") else "Cantor"
        self.lbl_status.setText(f"Tocando: {item['titulo']}{tag_ia}{tag_cache}  •  {prefixo_cantor}: {item['cantores_label']}")
        self.tocando = True

    def tocar_proxima_da_fila(self):
        self.tocando = False
        self.letras_atuais = []
        self.verso_atual_str = ""
        self.verso_proximo_str = ""
        self.box_teleprompter.setVisible(False)
        self.box_placar.setVisible(False)

        if self.cap:
            self.cap.release()
            self.cap = None

        if self.faixa_atual and not self.faixa_atual.get("em_cache"):
            for f in glob.glob(f"{self.faixa_atual.get('prefixo', 'nada')}*"):
                remover_caminho_seguro(f)
            remover_caminho_seguro(self.faixa_atual["demucs_dir"])
        self.faixa_atual = None

        self.instrumental = None
        self.instrumental_original = None
        self.guia_vocal = None
        self.guia_vocal_original = None
        self.slider_vol_guia.setEnabled(False)

        while self.fila and self.fila[0]["erro"]:
            self.fila.pop(0)
        self._renderizar_fila()

        if self.fila:
            proxima = self.fila[0]
            if proxima["pronto"]:
                self._carregar_faixa_na_tela(proxima)
            else:
                self.lbl_status.setText(f"Aguardando preparo de '{proxima['titulo']}' ({proxima['etapa']})...")
        else:
            self.lbl_video.clear()
            self.lbl_video.setText("AGUARDANDO FAIXA INSTRUMENTAL\n\n(Duplo clique ou F11 para Modo Palco)")
            self.lbl_status.setText("Fila finalizada")
            self.lbl_semitons_badge.setText("0 st")

    def alternar_pause(self):
        if not self.tocando:
            return
        self.pausado = not self.pausado
        self.btn_play_pause.setText("▶ Continuar" if self.pausado else "⏸ Pausar")

    def _iniciar_arraste_tempo(self):
        self.arrastando_progresso = True

    def _finalizar_arraste_tempo(self):
        if self.tocando and self.instrumental is not None:
            segundos = self.slider_progresso.value()
            self.posicao_atual = min(self.total_amostras - 1, int(segundos * self.sample_rate))
            self.ultimo_indice_letra = -2
            if self.cap:
                self.cap.set(cv2.CAP_PROP_POS_FRAMES, int(segundos * self.fps))
        self.arrastando_progresso = False

    def iniciar_stream_audio(self):
        rampa_in = np.linspace(0.0, 1.0, 32, dtype=np.float32)
        rampa_out = np.linspace(1.0, 0.0, 32, dtype=np.float32)
        buf_wifi_work = np.zeros(self.block_size, dtype=np.float32)
        buf_trecho_pad = np.zeros((self.block_size, 2), dtype=np.float32)
        buf_guia_pad = np.zeros((self.block_size, 2), dtype=np.float32)

        def audio_callback(indata, outdata, frames, time, status):
            nonlocal buf_wifi_work, buf_trecho_pad, buf_guia_pad
            if len(buf_wifi_work) != frames:
                buf_wifi_work = np.zeros(frames, dtype=np.float32)
                buf_trecho_pad = np.zeros((frames, 2), dtype=np.float32)
                buf_guia_pad = np.zeros((frames, 2), dtype=np.float32)
            else:
                buf_wifi_work.fill(0.0)

            voz_local = indata[:, 0] * self.volume_mic_local

            with self.lock_clientes_wifi:
                for cliente in self.clientes_wifi.values():
                    if cliente["buffering"]:
                        continue

                    chunks = cliente["chunks"]
                    sobra = cliente["sobra"]
                    partes = []
                    coletado = 0

                    if len(sobra) > 0:
                        partes.append(sobra)
                        coletado += len(sobra)
                        cliente["sobra"] = np.empty(0, dtype=np.float32)

                    while coletado < frames and chunks:
                        c = chunks.popleft()
                        partes.append(c)
                        coletado += len(c)

                    if coletado == 0:
                        cliente["buffering"] = True
                        cliente["em_silencio"] = True
                        continue

                    bloco = partes[0] if len(partes) == 1 else np.concatenate(partes)
                    if len(bloco) > frames:
                        cliente["sobra"] = bloco[frames:]
                        bloco = bloco[:frames]

                    if cliente["em_silencio"] and len(bloco) >= 32:
                        bloco = bloco.copy()
                        bloco[:32] *= rampa_in
                        cliente["em_silencio"] = False

                    if len(bloco) < frames:
                        if len(bloco) >= 32:
                            bloco = bloco.copy()
                            bloco[-32:] *= rampa_out
                        cliente["buffering"] = True
                        cliente["em_silencio"] = True

                    if not cliente["muted"] and cliente["vol"] > 0.0:
                        buf_wifi_work[:len(bloco)] += bloco * cliente["vol"]

            buf_wifi_work *= self.volume_mic_wifi_master
            voz_combinada = soft_limiter_inplace(voz_local + buf_wifi_work, threshold=0.75)
            np.nan_to_num(voz_combinada, copy=False, nan=0.0, posinf=0.0, neginf=0.0)

            if self.deesser_ativo:
                if not np.isfinite(self.deesser_lp_state) or abs(self.deesser_lp_state) > 10.0:
                    self.deesser_lp_state = 0.0
                    self.deesser_env = 0.0
                alpha_hp = 0.56
                lp = self.deesser_lp_state
                env = self.deesser_env
                for i in range(frames):
                    x = float(voz_combinada[i])
                    lp += alpha_hp * (x - lp)
                    hf = x - lp
                    abs_hf = abs(hf)
                    env = 0.85 * env + 0.15 * abs_hf if abs_hf > env else 0.992 * env + 0.008 * abs_hf
                    if env > 0.055:
                        atenuacao = min(0.65, (env - 0.055) * 4.5)
                        voz_combinada[i] = x - atenuacao * hf
                self.deesser_lp_state = lp
                self.deesser_env = env

            rms = float(np.sqrt(np.mean(np.square(voz_combinada))))
            self.nivel_vu_mic = min(100.0, rms * 380.0)
            self.ultimo_rms_voz = rms

            if frames <= len(self.buf_pitch):
                self.buf_pitch[:-frames] = self.buf_pitch[frames:]
                self.buf_pitch[-frames:] = voz_combinada

            sinal_voz = voz_combinada.reshape(1, frames)

            if self.pre_vocal_ativo:
                sinal_voz = self.cadeia_pre_vocal(sinal_voz, self.sample_rate, reset=False)

            if self.autotune_ativo and self.autotune is not None:
                sinal_voz = self.autotune(sinal_voz, self.sample_rate, reset=False)

            if self.ambiencia_ativa:
                voz_processada = self.cadeia_ambiencia(sinal_voz, self.sample_rate, reset=False)[0]
            else:
                voz_processada = sinal_voz[0]

            np.nan_to_num(voz_processada, copy=False, nan=0.0, posinf=0.0, neginf=0.0)

            if self.tocando and not self.pausado and self.instrumental is not None:
                atraso_vst = 0
                if self.autotune_ativo and self.autotune is not None:
                    atraso_vst = int(getattr(self.autotune, "reported_latency_samples", 0))

                pos_leitura = max(0, self.posicao_atual - atraso_vst)
                fim = pos_leitura + frames
                if fim <= self.total_amostras:
                    trecho_bruto = self.instrumental[pos_leitura:fim]
                else:
                    restante = max(0, self.total_amostras - pos_leitura)
                    buf_trecho_pad.fill(0.0)
                    if restante > 0:
                        buf_trecho_pad[:restante] = self.instrumental[pos_leitura:self.total_amostras]
                    trecho_bruto = buf_trecho_pad

                self.ultimo_rms_base = float(np.sqrt(np.mean(np.square(trecho_bruto))))
                self.posicao_atual += frames

                usar_guia = self.guia_vocal is not None and self.volume_guia_vocal > 0.001
                if usar_guia:
                    if fim <= self.total_amostras:
                        trecho_guia = self.guia_vocal[pos_leitura:fim]
                    else:
                        restante = max(0, self.total_amostras - pos_leitura)
                        buf_guia_pad.fill(0.0)
                        if restante > 0:
                            buf_guia_pad[:restante] = self.guia_vocal[pos_leitura:self.total_amostras]
                        trecho_guia = buf_guia_pad

                if outdata.shape[1] >= 2:
                    outdata[:, 0] = trecho_bruto[:, 0] * self.volume_base + voz_processada
                    outdata[:, 1] = trecho_bruto[:, 1] * self.volume_base + voz_processada
                    if usar_guia:
                        outdata[:, 0] += trecho_guia[:, 0] * self.volume_guia_vocal
                        outdata[:, 1] += trecho_guia[:, 1] * self.volume_guia_vocal
                    soft_limiter_inplace(outdata[:, 0], threshold=0.72)
                    soft_limiter_inplace(outdata[:, 1], threshold=0.72)
                else:
                    outdata[:, 0] = np.mean(trecho_bruto, axis=1) * self.volume_base + voz_processada
                    if usar_guia:
                        outdata[:, 0] += np.mean(trecho_guia, axis=1) * self.volume_guia_vocal
                    soft_limiter_inplace(outdata[:, 0], threshold=0.72)
            else:
                self.ultimo_rms_base = 0.0
                if outdata.shape[1] >= 2:
                    outdata[:, 0] = voz_processada
                    soft_limiter_inplace(outdata[:, 0], threshold=0.72)
                    outdata[:, 1] = outdata[:, 0]
                else:
                    outdata[:, 0] = voz_processada
                    soft_limiter_inplace(outdata[:, 0], threshold=0.72)

        configs_stream = []
        if os.name == "nt":
            configs_stream.append((sd.WasapiSettings(exclusive=False), 0.0))
            configs_stream.append((sd.WasapiSettings(exclusive=True), 0.0))
        configs_stream.append((None, 'low'))

        self.stream = None
        for extra_cfg, lat_cfg in configs_stream:
            try:
                self.stream = sd.Stream(
                    samplerate=self.sample_rate,
                    blocksize=self.block_size,
                    device=self.device_ids,
                    channels=self.device_channels,
                    dtype='float32',
                    latency=lat_cfg,
                    extra_settings=extra_cfg,
                    callback=audio_callback
                )
                self.stream.start()
                break
            except Exception:
                self.stream = None

    def _processar_analise_pitch_placar(self):
        if self.ultimo_rms_base > 0.010:
            self.blocos_ativos_musica += 1

        if self.ultimo_rms_voz > 0.012 and self.ultimo_rms_base > 0.010:
            midi_cantado, _ = estimar_pitch_midi(self.buf_pitch, self.sample_rate)
            if midi_cantado is not None:
                nota_arred = int(round(midi_cantado))
                nota_mod = nota_arred % 12
                na_escala = nota_mod in self.notas_escala_atual

                self.blocos_cantados_afinados += 1
                desvio_semitons = abs(midi_cantado - nota_arred)
                precisao_bloco = max(0.0, 1.0 - max(0.0, desvio_semitons - 0.08) * 2.2)
                self.soma_precisao_cents += precisao_bloco

        if na_escala:
            self.blocos_na_escala += 1.0

    def atualizar_interface_tempo_real(self):
        if self.stream is not None and not self.stream.active:
            try:
                self.stream.start()
            except Exception:
                pass

        self.vu_meter.setValue(int(self.nivel_vu_mic))

        if not self.tocando or self.cap is None:
            return

        if self.posicao_atual >= self.total_amostras:
            self._calcular_e_exibir_pontuacao_final()
            return

        if self.pausado:
            return

        self.contador_frames_ui += 1
        if self.contador_frames_ui % 2 == 0:
            self._processar_analise_pitch_placar()

        tempo_segundos = self.posicao_atual / self.sample_rate
        self._atualizar_teleprompter(tempo_segundos)

        if not self.arrastando_progresso:
            seg_int = int(tempo_segundos)
            self.slider_progresso.setValue(seg_int)
            self.lbl_tempo_atual.setText(f"{seg_int // 60:02d}:{seg_int % 60:02d}")

        frame_alvo = int(tempo_segundos * self.fps)
        frame_atual = int(self.cap.get(cv2.CAP_PROP_POS_FRAMES))

        if frame_alvo > frame_atual:
            while frame_atual < frame_alvo - 1:
                if not self.cap.grab():
                    return
                frame_atual += 1

            ret, frame = self.cap.read()
            if not ret:
                return

            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            h, w, ch = frame_rgb.shape
            img = QImage(frame_rgb.data, w, h, ch * w, QImage.Format_RGB888)
            pixmap = QPixmap.fromImage(img).scaled(
                self.lbl_video.size(), Qt.KeepAspectRatio, Qt.FastTransformation
            )
            pixmap = self._desenhar_reacoes_no_pixmap(pixmap)
            self.lbl_video.setPixmap(pixmap)

    def closeEvent(self, event):
        self.tocando = False
        if self.stream:
            self.stream.stop()
            self.stream.close()
        if self.cap:
            self.cap.release()
            self.cap = None
        for item in self.fila:
            item["cancelado"] = True
        self._limpar_temporarios_antigos()
        event.accept()


if __name__ == "__main__":
    multiprocessing.freeze_support()
    app = QApplication(sys.argv)
    janela = KaraokeWindow()
    janela.show()
    sys.exit(app.exec())