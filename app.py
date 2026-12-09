import json
import zipfile
from pathlib import Path
import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image

IMG_SIZE = (128, 128)

st.set_page_config(page_title="AgroCloud AI", page_icon="🍅", layout="centered")

# Protocolos de acción por enfermedad (clave = texto que aparece en el nombre de la clase)
PROTOCOLOS = {
    "healthy": {
        "diagnostico": "Hoja sana",
        "urgencia": "Ninguna",
        "tratamiento": "No se requiere tratamiento.",
        "prevencion": "Mantén riego en la base de la planta, buena ventilación y monitoreo semanal.",
    },
    "Bacterial_spot": {
        "diagnostico": "Mancha bacteriana",
        "urgencia": "Media",
        "tratamiento": "Retira hojas afectadas y aplica bactericida a base de cobre.",
        "prevencion": "Usa semilla certificada, evita regar por aspersión y rota cultivos.",
    },
    "Early_blight": {
        "diagnostico": "Tizón temprano (Alternaria)",
        "urgencia": "Media",
        "tratamiento": "Elimina hojas inferiores afectadas y aplica fungicida (clorotalonil o cobre).",
        "prevencion": "Rotación de cultivos, mulch y espaciamiento adecuado entre plantas.",
    },
    "Late_blight": {
        "diagnostico": "Tizón tardío (Phytophthora)",
        "urgencia": "ALTA",
        "tratamiento": "Aísla y destruye plantas afectadas; aplica fungicida sistémico de inmediato.",
        "prevencion": "Evita humedad foliar prolongada, usa variedades resistentes y vigila el clima.",
    },
    "Leaf_Mold": {
        "diagnostico": "Moho de la hoja",
        "urgencia": "Media",
        "tratamiento": "Mejora la ventilación, reduce humedad y aplica fungicida.",
        "prevencion": "Controla humedad en invernadero y poda para airear el follaje.",
    },
    "Septoria_leaf_spot": {
        "diagnostico": "Mancha foliar por Septoria",
        "urgencia": "Media",
        "tratamiento": "Retira hojas con manchas y aplica fungicida preventivo.",
        "prevencion": "Rotación, limpieza de residuos y riego en la base.",
    },
    "Spider_mites": {
        "diagnostico": "Ácaros (araña roja)",
        "urgencia": "Media",
        "tratamiento": "Aplica acaricida o jabón insecticida; lava el envés de las hojas.",
        "prevencion": "Evita estrés hídrico y polvo; fomenta enemigos naturales.",
    },
    "Target_Spot": {
        "diagnostico": "Mancha foliar (Target spot)",
        "urgencia": "Media",
        "tratamiento": "Aplica fungicida y retira hojas muy afectadas.",
        "prevencion": "Mejora ventilación y evita exceso de nitrógeno.",
    },
    "Yellow_Leaf_Curl_Virus": {
        "diagnostico": "Virus del enrollamiento amarillo (TYLCV)",
        "urgencia": "ALTA",
        "tratamiento": "Elimina plantas infectadas y controla la mosca blanca (transmisor).",
        "prevencion": "Mallas anti-insectos, trampas amarillas y variedades tolerantes.",
    },
    "mosaic_virus": {
        "diagnostico": "Virus del mosaico del tomate",
        "urgencia": "ALTA",
        "tratamiento": "Destruye plantas infectadas; no hay cura química.",
        "prevencion": "Desinfecta herramientas y manos; usa semilla certificada.",
    },
}


def buscar_protocolo(nombre_clase: str):
    for clave, datos in PROTOCOLOS.items():
        if clave.lower() in nombre_clase.lower():
            return datos
    return None


BASE = Path(__file__).parent


def buscar_archivo(condicion):
    """Busca un archivo en el repositorio (raíz o subcarpetas)."""
    for p in sorted(BASE.rglob("*")):
        if p.is_file() and ".git" not in p.parts and condicion(p.name.lower()):
            return p
    return None


@st.cache_resource
def cargar_recursos():
    ruta_modelo = buscar_archivo(lambda n: n.endswith(".keras"))
    ruta_clases = buscar_archivo(lambda n: n.startswith("clases") and n.endswith(".json"))
    if ruta_modelo is None or ruta_clases is None:
        archivos = [str(p.relative_to(BASE)) for p in sorted(BASE.rglob("*")) if p.is_file() and ".git" not in p.parts]
        raise FileNotFoundError(
            f"No encuentro modelo (.keras) o clases (.json). Archivos en el repositorio: {archivos}"
        )
    if not zipfile.is_zipfile(ruta_modelo):
        peso = ruta_modelo.stat().st_size
        inicio = ruta_modelo.read_bytes()[:150]
        raise ValueError(
            f"El archivo {ruta_modelo.name} existe pero NO es un .keras válido (zip). "
            f"Peso en el servidor: {peso} bytes (el correcto pesa ~6,495,276). "
            f"Primeros bytes: {inicio!r}"
        )
    modelo = tf.keras.models.load_model(str(ruta_modelo), compile=False)
    with open(ruta_clases, encoding="utf-8") as f:
        clases = json.load(f)
    return modelo, clases


st.title("🍅 AgroCloud AI")
st.caption("Diagnóstico inteligente de hojas de tomate con visión por computadora")

try:
    modelo, clases = cargar_recursos()
except Exception as e:
    st.error("No se pudo cargar el modelo")
    st.exception(e)
    st.stop()

archivo = st.file_uploader("Sube la imagen de una hoja", type=["jpg", "jpeg", "png"])

if archivo:
    img = Image.open(archivo).convert("RGB")
    st.image(img, caption="Imagen cargada", use_container_width=True)

    x = np.expand_dims(np.array(img.resize(IMG_SIZE), dtype="float32"), axis=0)
    probs = modelo.predict(x, verbose=0)[0]
    idx = int(np.argmax(probs))
    conf = float(probs[idx])
    nombre = clases[idx]
    info = buscar_protocolo(nombre)

    st.subheader("Resultado")
    st.metric("Clase detectada", nombre.replace("Tomato___", "").replace("_", " "), f"{conf*100:.1f}% de confianza")

    if conf < 0.60:
        st.warning("Confianza baja: toma otra foto con mejor luz y la hoja centrada.")

    if info:
        urg = info["urgencia"]
        if urg == "ALTA":
            st.error(f"Urgencia: {urg}")
        elif urg == "Media":
            st.warning(f"Urgencia: {urg}")
        else:
            st.success(f"Urgencia: {urg}")
        st.markdown(f"**Diagnóstico:** {info['diagnostico']}")
        st.markdown(f"**Tratamiento recomendado:** {info['tratamiento']}")
        st.markdown(f"**Prevención:** {info['prevencion']}")

    with st.expander("Ver probabilidades por clase"):
        top = np.argsort(probs)[::-1][:5]
        for i in top:
            st.write(f"{clases[i].replace('Tomato___', '')}: {probs[i]*100:.1f}%")
            st.progress(float(probs[i]))
else:
    st.info("Sube una imagen para obtener el diagnóstico y el protocolo de acción.")
