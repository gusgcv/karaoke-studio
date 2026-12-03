# Karaokê Studio Pro

Aplicação desktop para Windows com processamento vocal em tempo real, remoção de voz por IA, sincronização de letras e sala colaborativa via rede local (Wi-Fi) para smartphones.

## Principais Recursos

- **Cadeia Vocal em Tempo Real (Baixa Latência):** Roteamento WASAPI com buffer configurável (`128 samples`), Noise Gate, Compressor, De-Esser, Reverb, Delay e suporte automático a plugins **VST3** de correção de afinação (`MAutoPitch`, `Graillon`, `GSnap`).
- **Separação de Stems por IA & Cache Local:** Download direto do YouTube (`yt-dlp`), separação de instrumental e voz guia via **Demucs** (`htdemucs`), detecção automática de tonalidade/escala (`librosa`) e cache inteligente em disco (`cache_karaoke/`).
- **Teleprompter Sincronizado:** Busca automática de letras `.LRC` (`syncedlyrics`) com ajuste fino de atraso/adiantamento em tempo real.
- **Sala Jam via QR Code (WebSockets):** Convidados entram pelo navegador do celular na rede local para pedir músicas, enviar reações ao vivo, acompanhar a letra, usar o smartphone como microfone sem fio (PCM 48 kHz) e controlar a mesa de som via PIN de anfitrião.
- **Fila Justa & Pontuação:** Escalonamento automático Round-Robin entre cantores, suporte a duetos e placar baseado em precisão de afinação, aderência à escala e interação da plateia.

## Requisitos

- **Sistema Operacional:** Windows 10/11 (recomendado driver **Windows WASAPI**)
- **Python:** 3.10 ou superior
- **Plugin VST3 (Opcional):** Instale um plugin gratuito compatível em `C:\Program Files\Common Files\VST3\` ou coloque o `.vst3` na pasta `plugins/` na raiz do projeto.

## Instalação e Execução

```bash
# 1. Crie e ative o ambiente virtual
python -m venv venv
venv\Scripts\activate

# 2. Instale as dependências
pip install -r requirements.txt

# 3. Execute o aplicativo
python karaoke_app.py