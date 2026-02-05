import os
import random
import shutil
from pathlib import Path

import cv2
from tqdm import tqdm

# --- CONFIGURACIÓN ---
# Carpeta donde se creará el dataset limpio
OUTPUT_DIR = "dataset_clean"
TARGET_WIDTH = 640  # Ancho máximo para optimizar YOLO
TARGET_FPS = 30     # Estandarizar FPS

# MAPEO: "Nombre de tu carpeta real" -> "Clase Destino"
# Ajusta las rutas si difieren ligeramente de tu sistema
SOURCE_MAPPING = {
    # CLASE ROBO (SHOPLIFTING)
    "data/raw/1-acting-environment-movments/shoplifting": "shoplifting",
    "data/raw/2-cutted-videos/shoplifting": "shoplifting",
    "data/raw/3-supermarket-ccv-clips": "shoplifting",
    "data/raw/5-acting-environment-supermarket/shop lifters": "shoplifting",

    # CLASE NORMAL
    "data/raw/1-acting-environment-movments/normal": "normal",
    "data/raw/2-cutted-videos/normal": "normal",
    "data/raw/5-acting-environment-supermarket/non shop lifters": "normal",

    # CLASE REPOSICIÓN (RESTOCK)
    "data/raw/Putting something on a surface": "restock",

    # CUARENTENA (Videos Largos - Se mueven sin procesar)
    "data/raw/MERL_Shopping": "to_be_cut",
    "data/raw/4-yt-sohplifter-cctv": "to_be_cut",
    "data/raw/6-commented-shoplifting": "to_be_cut"
}

# Extensiones validas de video (Ignoramos .wav, .txt, etc)
VALID_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".mpg", ".m4v"}

def setup_directories():
    """Crea la estructura de carpetas train/test"""
    if os.path.exists(OUTPUT_DIR):
        print(f"⚠️ La carpeta '{OUTPUT_DIR}' ya existe. Asegúrate de no sobrescribir nada importante.")
    
    structure = [
        "train/shoplifting", "train/normal", "train/restock",
        "test/shoplifting", "test/normal", "test/restock",
        "to_be_cut"
    ]
    for folder in structure:
        os.makedirs(os.path.join(OUTPUT_DIR, folder), exist_ok=True)

def process_video(input_path, output_path):
    """Lee, redimensiona y guarda el video estandarizado."""
    try:
        cap = cv2.VideoCapture(str(input_path))
        if not cap.isOpened():
            return False

        # Obtener info original
        orig_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        orig_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        
        if fps <= 0: fps = 25 # Fallback
        
        # Calcular nuevas dimensiones (Mantener Aspect Ratio)
        if orig_w > TARGET_WIDTH:
            scale = TARGET_WIDTH / orig_w
            new_w = TARGET_WIDTH
            new_h = int(orig_h * scale)
        else:
            new_w, new_h = orig_w, orig_h

        # Configurar Writer
        # 'mp4v' es bastante compatible. Si falla, prueba 'avc1'
        fourcc = cv2.VideoWriter_fourcc(*'mp4v') 
        out = cv2.VideoWriter(str(output_path), fourcc, TARGET_FPS, (new_w, new_h))

        while True:
            ret, frame = cap.read()
            if not ret: break
            
            # Redimensionar frame
            if (new_w, new_h) != (orig_w, orig_h):
                frame = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_AREA)
            
            out.write(frame)

        cap.release()
        out.release()
        return True
    except Exception as e:
        print(f"Error procesando {input_path.name}: {e}")
        return False

def main():
    setup_directories()
    
    # Recorremos el mapeo
    for source_folder, target_class in SOURCE_MAPPING.items():
        source_path = Path(source_folder)
        
        if not source_path.exists():
            print(f"❌ Ruta no encontrada: {source_folder} (Saltando...)")
            continue

        print(f"\n📂 Procesando carpeta: {source_folder} -> Clase: {target_class}")
        
        # Obtener lista de videos validos
        files = [f for f in source_path.rglob("*") if f.suffix.lower() in VALID_EXTS]
        
        if target_class == "to_be_cut":
            # Si es cuarentena, solo copiamos (rápido)
            dest_folder = Path(OUTPUT_DIR) / "to_be_cut" / source_path.name
            dest_folder.mkdir(exist_ok=True)
            for f in tqdm(files, desc="Copiando a Cuarentena"):
                shutil.copy(f, dest_folder / f.name)
            continue

        # Procesamiento normal (Resize + Split)
        processed_count = 0
        for f in tqdm(files, desc=f"Normalizando {target_class}"):
            # Decidir Split (80% train, 20% test)
            split = "train" if random.random() > 0.2 else "test"
            
            dest_folder = Path(OUTPUT_DIR) / split / target_class
            dest_filename = f"{source_path.name}_{f.stem}.mp4" # Evitar duplicados de nombre
            dest_path = dest_folder / dest_filename
            
            # Procesar
            success = process_video(f, dest_path)
            if success:
                processed_count += 1
                
        print(f"✅ Terminados {processed_count} videos en {target_class}")

if __name__ == "__main__":
    # Asegúrate de tener opencv instalado: pip install opencv-python tqdm
    main()