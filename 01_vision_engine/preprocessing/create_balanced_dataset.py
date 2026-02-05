import json
import random
import shutil
from pathlib import Path

from tqdm import tqdm

# === CONFIGURACIÓN ===
# Rutas relativas a la raíz del proyecto
NEW_DATASET_RAW = Path("01_vision_engine/datasets/raw/person-pose-2.coco") 
OLD_DATASET_UNIFIED = Path("01_vision_engine/datasets/unified")
OUTPUT_DIR = Path("01_vision_engine/datasets/balanced_v2")

# Porcentaje de estantes a mantener (20% es suficiente para recordar qué es un item)
RETAIL_KEEP_RATIO = 0.20 

def convert_coco_to_yolo(json_file, src_img_dir, dest_img_dir, dest_lbl_dir, prefix="p2"):
    """Convierte el nuevo dataset person-2 a YOLO"""
    if not json_file.exists():
        print(f"⚠️ No se encontró {json_file}, saltando...")
        return

    with open(json_file) as f:
        data = json.load(f)

    images = {img['id']: img for img in data['images']}
    annotations = {img['id']: [] for img in data['images']}
    for ann in data['annotations']:
        annotations[ann['image_id']].append(ann)

    for img_id, img_data in tqdm(images.items(), desc=f"Procesando {prefix}"):
        file_name = img_data['file_name']
        src_path = src_img_dir / file_name
        
        if not src_path.exists(): continue

        # Copiar imagen con prefijo para evitar colisiones
        new_filename = f"{prefix}_{file_name}"
        shutil.copy2(src_path, dest_img_dir / new_filename)

        # Crear Label
        img_w, img_h = img_data['width'], img_data['height']
        yolo_lines = []
        
        for ann in annotations[img_id]:
            # ID Mapping: En tu JSON nuevo, Person es ID 0. En YOLO queremos ID 0.
            # No hay items en este dataset nuevo.
            cat_id = 0 
            
            # BBox
            bbox = ann['bbox']
            x_c = (bbox[0] + bbox[2]/2) / img_w
            y_c = (bbox[1] + bbox[3]/2) / img_h
            w = bbox[2] / img_w
            h = bbox[3] / img_h
            
            # Keypoints
            kpts_str = ""
            if 'keypoints' in ann:
                raw = ann['keypoints']
                kpts = []
                for i in range(0, len(raw), 3):
                    kx = raw[i] / img_w
                    ky = raw[i+1] / img_h
                    kv = raw[i+2]
                    if kv == 0: kx, ky = 0, 0
                    kpts.extend([f"{kx:.5f}", f"{ky:.5f}", str(kv)])
                kpts_str = " " + " ".join(kpts)
            else:
                # Si falla, relleno dummy
                kpts_str = " " + " ".join(["0.00 0.00 0"] * 17)

            yolo_lines.append(f"{cat_id} {x_c:.6f} {y_c:.6f} {w:.6f} {h:.6f}{kpts_str}")

        if yolo_lines:
            txt_name = Path(new_filename).with_suffix(".txt")
            with open(dest_lbl_dir / txt_name, "w") as f:
                f.write("\n".join(yolo_lines))

def copy_subset_from_unified(split_name, dest_img_dir, dest_lbl_dir):
    """Copia selectivamente del dataset unified anterior"""
    src_img_dir = OLD_DATASET_UNIFIED / "images" / split_name
    # Mapeo de nombres de split (unified usaba 'val', este script usa 'valid' o 'val' según carpeta)
    if not src_img_dir.exists() and split_name == 'valid': src_img_dir = OLD_DATASET_UNIFIED / "images" / "val"
    
    src_lbl_dir = OLD_DATASET_UNIFIED / "labels" / src_img_dir.name # Asegurar match
    
    if not src_img_dir.exists():
        print(f"⚠️ No existe unified/{split_name}, saltando mezcla...")
        return

    files = list(src_img_dir.glob("*.jpg"))
    print(f"Mezclando desde Unified ({split_name}): Analizando {len(files)} archivos...")

    count_p = 0
    count_r = 0

    for img_path in files:
        fname = img_path.name
        txt_name = img_path.with_suffix(".txt").name
        src_txt = src_lbl_dir / txt_name

        if not src_txt.exists(): continue

        # LÓGICA DE BALANCEO
        should_copy = False
        
        # 1. Si es Persona antigua (cctv_, person_) -> COPIAR SIEMPRE
        if fname.startswith("cctv_") or fname.startswith("person_"):
            should_copy = True
            count_p += 1
            
        # 2. Si es Retail antigua (retail_) -> COPIAR SOLO EL 20%
        elif fname.startswith("retail_"):
            if random.random() < RETAIL_KEEP_RATIO:
                should_copy = True
                count_r += 1
        
        if should_copy:
            shutil.copy2(img_path, dest_img_dir / fname)
            shutil.copy2(src_txt, dest_lbl_dir / txt_name)

    print(f"   -> Agregados: {count_p} Personas (Old), {count_r} Retail (Subsampled)")

def main():
    if OUTPUT_DIR.exists():
        print(f"Borrado directorio previo: {OUTPUT_DIR}")
        shutil.rmtree(OUTPUT_DIR)

    # Estructura del nuevo dataset raw (ajusta nombres si tu carpeta se llama 'val' o 'valid')
    splits = {
        'train': 'train',
        'val': 'valid', # A veces roboflow baja como valid
        'test': 'test'
    }

    for target_split, raw_folder_name in splits.items():
        print(f"\n🚀 Generando SPLIT: {target_split.upper()}")
        
        # Crear directorios destino
        d_img = OUTPUT_DIR / "images" / target_split
        d_lbl = OUTPUT_DIR / "labels" / target_split
        d_img.mkdir(parents=True, exist_ok=True)
        d_lbl.mkdir(parents=True, exist_ok=True)

        # 1. Procesar NUEVO dataset (Person-2)
        raw_split_dir = NEW_DATASET_RAW / raw_folder_name
        json_file = raw_split_dir / "_annotations.coco.json"
        # Si no encuentras el json en 'valid', prueba en 'val'
        if not json_file.exists() and raw_folder_name == 'valid':
             raw_split_dir = NEW_DATASET_RAW / 'val'
             json_file = raw_split_dir / "_annotations.coco.json"

        convert_coco_to_yolo(json_file, raw_split_dir, d_img, d_lbl)

        # 2. Mezclar con VIEJO dataset (Unified) - Solo para train y val
        # Para test, mejor usamos solo lo nuevo para ver la métrica real de personas
        if target_split in ['train', 'val']:
            copy_subset_from_unified(target_split, d_img, d_lbl)

    print("\n✅ Dataset Balanceado creado en: datasets/balanced_v2")

if __name__ == "__main__":
    main()