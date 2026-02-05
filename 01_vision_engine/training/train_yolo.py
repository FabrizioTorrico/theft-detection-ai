import os
from functools import cache
from pathlib import Path

import yaml
from ultralytics import YOLO


def main():
    # --- RUTAS ---
    current_script_dir = Path(__file__).resolve().parent
    # Ajusta esto a tu estructura real
    dataset_dir = (current_script_dir.parent / "datasets" / "unified").resolve()
    yaml_path = current_script_dir / "data.yaml"
    temp_yaml_path = current_script_dir / "data_run.yaml"

    # --- CONFIGURACIÓN DEL PROYECTO ---
    project_name = 'antitheft_project'
    run_name = 'yolo_s_cctv_run1'
    
    # Ruta donde DEBERÍA aparecer el last.pt
    # Nota: YOLO crea la estructura project/name/weights/last.pt
    weights_dir = Path(current_script_dir) / project_name / run_name / "weights"
    last_ckpt = weights_dir / "last.pt"

    # --- GENERAR YAML ---
    if not dataset_dir.exists():
        raise FileNotFoundError(f"❌ No encuentro el dataset en: {dataset_dir}")

    with open(yaml_path, 'r') as f:
        config = yaml.safe_load(f)
    config['path'] = str(dataset_dir)
    with open(temp_yaml_path, 'w') as f:
        yaml.dump(config, f)

    # --- LÓGICA DE RESUME ---
    # Verificar si existe un checkpoint previo
    if last_ckpt.exists():
        print(f"🔄 Checkpoint encontrado en: {last_ckpt}")
        print(">> REANUDANDO ENTRENAMIENTO...")
        model = YOLO(str(last_ckpt))  # Cargamos el checkpoint
        resume_mode = True
    else:
        print("🆕 No se encontró checkpoint o el Epoch 1 no terminó.")
        print(">> INICIANDO ENTRENAMIENTO DESDE CERO...")
        model = YOLO('yolo26s-pose.pt') # Modelo base (asegúrate que el nombre sea correcto)
        resume_mode = False

    # --- ENTRENAMIENTO ---
    try:
        model.train(
            data=str(temp_yaml_path),
            resume=resume_mode,  # <--- ESTO ES CRUCIAL
            
            # Parámetros (solo se usan si resume=False, si es True se ignoran)
            epochs=150,
            imgsz=640,
            batch=12,
            device=0,
            patience=40,
            workers=8,
            
            # Guardado
            project=project_name,
            name=run_name,
            exist_ok=True, # Permite usar la misma carpeta
            save=True,     # OBLIGATORIO para crear last.pt
            
            # Augmentations (ejemplo)
            degrees=15.0,
            mosaic=1.0,
            
            # Loss gains
            pose=12.0,
            box=7.5,
            cache=True
        )
        
    finally:
        if temp_yaml_path.exists():
            os.remove(temp_yaml_path)
            print("Limpieza completada.")

if __name__ == '__main__':
    main()