import json
import os
import shutil
from pathlib import Path

from tqdm import tqdm  # pip install tqdm (para barra de progreso)

# === CONFIGURACIÓN ===
BASE_DIR = Path("01_vision_engine/datasets/raw")
OUTPUT_DIR = Path("01_vision_engine/datasets/unified")

# Mapeo: {NombreCarpeta: {ID_Original: ID_Nuevo}}
# ID Nuevo 0: Persona, 1: Item
ID_MAP = {
    'cctv-pose.coco':   {2: 0}, 
    'person-pose.coco': {1: 0},
    'retail.v1i.coco':  {1: 1, 2: 1} # Agrego el 2 por seguridad si hubiera basura
}

# Definición de los datasets y sus subcarpetas
# El script buscará automáticamente el .json dentro de estas rutas
DATASETS_CONFIG = [
    "cctv-pose.coco",
    "person-pose.coco",
    "retail.v1i.coco"
]

SPLITS = ["train", "valid", "test"]

def find_json_file(dir_path):
    """Busca el primer archivo .json en el directorio."""
    if not dir_path.exists():
        return None
    jsons = list(dir_path.glob("*.json"))
    if jsons:
        return jsons[0]
    return None

def convert_dataset():
    # Limpiar/Crear directorio de salida
    if OUTPUT_DIR.exists():
        print(f"Nota: La carpeta {OUTPUT_DIR} ya existe. Se fusionarán/sobrescribirán archivos.")
    
    for split in SPLITS:
        print(f"\n🚀 Procesando SPLIT: {split.upper()}")
        
        # Crear carpetas destino (valid -> val para YOLO)
        yolo_split_name = "val" if split == "valid" else split
        dest_img_dir = OUTPUT_DIR / "images" / yolo_split_name
        dest_lbl_dir = OUTPUT_DIR / "labels" / yolo_split_name
        
        dest_img_dir.mkdir(parents=True, exist_ok=True)
        dest_lbl_dir.mkdir(parents=True, exist_ok=True)

        for ds_name in DATASETS_CONFIG:
            # Ruta fuente
            src_dir = BASE_DIR / ds_name / split
            json_file = find_json_file(src_dir)

            # 1. Chequeo de seguridad: Si no existe la carpeta (caso retail/test), saltar
            if not src_dir.exists() or not json_file:
                print(f"   ⚠️  Saltando {ds_name}/{split} (No encontrado o sin JSON)")
                continue

            print(f"   📂 Procesando {ds_name}...")
            
            with open(json_file, 'r') as f:
                data = json.load(f)

            # Indexar imágenes por ID para acceso rápido
            images_dict = {img['id']: img for img in data['images']}
            
            # Agrupar anotaciones por imagen_id
            annotations_map = {}
            for ann in data['annotations']:
                img_id = ann['image_id']
                if img_id not in annotations_map:
                    annotations_map[img_id] = []
                annotations_map[img_id].append(ann)

            # Iterar sobre las imágenes y procesar
            for img_id, img_info in tqdm(images_dict.items(), desc=f"      Convirtiendo {ds_name}", leave=False):
                file_name = img_info['file_name']
                src_img_path = src_dir / file_name
                
                # Verificar que la imagen existe físicamente
                if not src_img_path.exists():
                    continue

                img_w = img_info['width']
                img_h = img_info['height']
                yolo_lines = []

                # Obtener anotaciones para esta imagen
                anns = annotations_map.get(img_id, [])
                
                for ann in anns:
                    cat_id = ann['category_id']
                    
                    # Obtener mapeo de clase
                    mapping = ID_MAP.get(ds_name)
                    if (mapping is None) or (cat_id not in mapping):
                        continue # Ignorar clases no mapeadas
                    
                    new_id = mapping[cat_id]

                    # Conversión BBOX (COCO xywh -> YOLO xywh normalizado)
                    bbox = ann['bbox'] # x_min, y_min, w, h
                    x_center = (bbox[0] + bbox[2] / 2) / img_w
                    y_center = (bbox[1] + bbox[3] / 2) / img_h
                    w = bbox[2] / img_w
                    h = bbox[3] / img_h
                    
                    # Limitar coordenadas a [0, 1] por seguridad
                    x_center = max(0, min(1, x_center))
                    y_center = max(0, min(1, y_center))
                    w = max(0, min(1, w))
                    h = max(0, min(1, h))

                    # Manejo de Keypoints
                    kpts_str = ""
                    # Caso A: Es Persona (ID 0) Y tiene keypoints en el JSON
                    if new_id == 0 and 'keypoints' in ann:
                        raw_kpts = ann['keypoints']
                        kpts_list = []
                        # COCO son 17 puntos * 3 (x,y,v)
                        for i in range(0, len(raw_kpts), 3):
                            kx = raw_kpts[i] / img_w
                            ky = raw_kpts[i+1] / img_h
                            kv = raw_kpts[i+2]
                            if kv == 0: kx, ky = 0, 0 # Limpiar ruido
                            kpts_list.extend([f"{kx:.5f}", f"{ky:.5f}", str(kv)])
                        kpts_str = " " + " ".join(kpts_list)
                    
                    # Caso B: Es Item (ID 1) O Persona sin keypoints -> Rellenar ceros
                    else:
                        dummy_kpts = ["0.00 0.00 0"] * 17
                        kpts_str = " " + " ".join(dummy_kpts)

                    yolo_lines.append(f"{new_id} {x_center:.6f} {y_center:.6f} {w:.6f} {h:.6f}{kpts_str}")

                # Guardar solo si hay etiquetas válidas
                if yolo_lines:
                    # Copiar imagen
                    # Usamos un prefijo para evitar que 'imagen1.jpg' de retail sobrescriba a 'imagen1.jpg' de cctv
                    prefix = ds_name.split('.')[0] # cctv, person, retail
                    new_filename = f"{prefix}_{file_name}"
                    
                    shutil.copy2(src_img_path, dest_img_dir / new_filename)
                    
                    # Guardar TXT
                    txt_name = Path(new_filename).with_suffix('.txt')
                    with open(dest_lbl_dir / txt_name, 'w') as f_out:
                        f_out.write("\n".join(yolo_lines))

if __name__ == "__main__":
    # Instalar tqdm si no existe: pip install tqdm
    try:
        convert_dataset()
        print("\n✅ ¡Conversión completada exitosamente!")
        print(f"📁 Datos guardados en: {OUTPUT_DIR}")
    except Exception as e:
        print(f"\n❌ Error fatal: {e}")