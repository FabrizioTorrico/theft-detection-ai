import os
from pathlib import Path

import yaml
from ultralytics import YOLO


def main():
    # --- 1. CONFIGURACIÓN DE RUTAS ABSOLUTAS ---
    # Esto asegura que no importa desde dónde ejecutes pixi, las carpetas sean correctas
    script_path = Path(__file__).resolve()
    training_dir = script_path.parent  # .../01_vision_engine/training
    
    # Dataset balanceado (v2)
    dataset_dir = (training_dir.parent / "datasets" / "balanced_v2").resolve()
    
    # Carpeta donde se guardarán los resultados (runs)
    project_dir = training_dir / "runs"
    
    # Nombre del experimento
    run_name = 'yolo_refined_v2'

    # --- 2. BUSCAR EL MEJOR MODELO PREVIO ---
    # Buscamos en la carpeta runs anterior o en weights manual
    # Ajusta esta ruta si tu 'best.pt' está en otro lado específico
    candidates = list(project_dir.rglob("weights/best.pt"))
    
    # Si no encuentra en runs, busca en una carpeta 'weights' local
    if not candidates:
        candidates = list((training_dir / "weights").glob("best.pt"))

    if candidates:
        # Tomamos el más reciente modificado
        prev_model_path = max(candidates, key=lambda p: p.stat().st_mtime)
        print(f"✅ Cargando cerebro previo: {prev_model_path}")
        model_name = str(prev_model_path)
    else:
        print("⚠️ NO se encontró un best.pt previo. Se descargará el base (NO IDEAL).")
        model_name = 'yolo11s-pose.pt' # O yolo26s-pose.pt

    # --- 3. CREAR YAML TEMPORAL ---
    yaml_data = {
        'path': str(dataset_dir),
        'train': 'images/train',
        'val': 'images/val',
        'test': 'images/test',
        'kpt_shape': [17, 3],
        'flip_idx': [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16],
        'names': {0: 'persona', 1: 'item'}
    }
    
    temp_yaml = training_dir / "data_refined_auto.yaml"
    with open(temp_yaml, 'w') as f:
        yaml.dump(yaml_data, f)

    # --- 4. ENTRENAMIENTO DE REFINAMIENTO ---
    print(f"📂 Los resultados se guardarán en: {project_dir}/{run_name}")
    
    model = YOLO(model_name)
    
    try:
        results = model.train(
            data=str(temp_yaml),
            
            # --- Control de Guardado ---
            project=str(project_dir), # Ruta absoluta para que no se pierda
            name=run_name,
            exist_ok=True,            # Si existe, escribe dentro (incrementa exp, exp2...)
            save=True,                # Guardar last.pt y best.pt
            save_period=-1,           # -1: Solo guarda last/best. Pon 10 para guardar cada 10 épocas.
            
            # --- Hiperparámetros de Refinamiento ---
            epochs=70,
            imgsz=640,
            batch=12,
            device=0,
            
            # Ajuste Fino (Learning Rate bajo)
            lr0=0.005,
            lrf=0.005,
            warmup_epochs=0,
            
            # Importancia de la Pose (Tu objetivo principal)
            pose=15.0,
            box=7.5,
            cls=0.5,
            
            # Aumentos CCTV
            degrees=15.0,
            perspective=0.005,
            mosaic=1.0, 
        )
        print(f"✅ Entrenamiento finalizado. Modelo en: {project_dir}/{run_name}/weights/best.pt")

    finally:
        if temp_yaml.exists():
            os.remove(temp_yaml)

if __name__ == "__main__":
    main()