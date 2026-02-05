import random
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

# === CONFIGURACIÓN ===
# Rutas absolutas para evitar confusión
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
VIDEOS_DIR = PROJECT_ROOT / "02_temporal_engine/data_sequences/clean/to_be_cut"

# Modelos
MODEL_A_PATH = PROJECT_ROOT / "01_vision_engine/training/runs/pose/antitheft_project/yolo_s_cctv_run1/weights/best.pt"
MODEL_B_PATH = PROJECT_ROOT / "01_vision_engine/training/runs/yolo_refined_v2/weights/best.pt"

def clean_and_resize(plot_img, target_shape):
    """Asegura que la imagen tenga el tamaño correcto para el stack horizontal."""
    if plot_img.shape != target_shape:
        return cv2.resize(plot_img, (target_shape[1], target_shape[0]))
    return plot_img

def compare_videos():
    # 1. Cargar modelos (solo una vez)
    print(f"🔹 Cargando Modelo A (Base): {MODEL_A_PATH.name}")
    try:
        model_a = YOLO(MODEL_A_PATH)
    except Exception as e:
        print(f"❌ Error cargando Modelo A: {e}")
        return

    print(f"🔹 Cargando Modelo B (Refinado): {MODEL_B_PATH.name}")
    try:
        model_b = YOLO(MODEL_B_PATH)
    except Exception as e:
        print(f"❌ Error cargando Modelo B: {e}")
        return

    # 2. Buscar videos
    video_extensions = ['*.mp4', '*.avi', '*.mov', '*.mkv']
    all_videos = []
    for ext in video_extensions:
        all_videos.extend(list(VIDEOS_DIR.rglob(ext)))
    
    if not all_videos:
        print(f"❌ No se encontraron videos en: {VIDEOS_DIR}")
        return

    # Mezclar y seleccionar
    random.shuffle(all_videos)
    print(f"✅ Se encontraron {len(all_videos)} videos. Iniciando loop aleatorio...")

    # Configuración de ventana
    cv2.namedWindow("VS Battle", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("VS Battle", 1280, 720)

    # 3. Loop por videos
    for video_path in all_videos:
        print(f"\n🎬 Reproduciendo: {video_path.name}")
        cap = cv2.VideoCapture(str(video_path))
        
        paused = False
        
        # Leer primer frame
        success, frame = cap.read()
        if not success:
            print("Video vacío o error. Saltando...")
            cap.release()
            continue

        while success:
            # --- PROCESAMIENTO ---
            # Inferencia
            res_a = model_a(frame, verbose=False, conf=0.4, iou=0.5)[0]
            res_b = model_b(frame, verbose=False, conf=0.4, iou=0.5)[0]

            plot_a = res_a.plot()
            plot_b = res_b.plot()
            
            # Ajustar B al tamaño de A si difieren
            plot_b = clean_and_resize(plot_b, plot_a.shape)
            
            # Unir
            combined_view = np.hstack((plot_a, plot_b))
            h, w, _ = plot_a.shape

            # --- UI OVERLAY ---
            # Etiquetas Modelos
            cv2.putText(combined_view, "MODELO BASE", (50, 50), 
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2, cv2.LINE_AA)
            cv2.putText(combined_view, "MODELO REFINADO", (w + 50, 50), 
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2, cv2.LINE_AA)
            
            # Estado Pausa
            status_text = "PAUSED" if paused else "PLAYING"
            color_status = (0, 255, 255) if paused else (0, 255, 0)
            cv2.putText(combined_view, f"STATUS: {status_text}", (50, 100),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, color_status, 2)

            # Controles
            help_text = "[SPACE] Pause/Play | [Left/Right] Step | [N] Next | [Q] Quit"
            cv2.putText(combined_view, help_text, (50, h - 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

            cv2.imshow("VS Battle", combined_view)

            # --- INPUT HANDLING ---
            # Si está pausado, espera indefinidamente (0). Si corre, espera 1ms
            key = cv2.waitKey(0 if paused else 1) & 0xFF
            
            need_new_frame = False

            # Navegación Global
            if key == ord('q'):
                cap.release()
                cv2.destroyAllWindows()
                print("👋 Saliendo...")
                return
            elif key == ord('n'):
                print("⏭️ Siguiente video...")
                break

            # Control de Reproducción
            if key == ord(' '):
                paused = not paused
                # Al quitar pausa, no forzamos frame nuevo inmediatamente, 
                # dejamos que el loop y el timeout de waitKey(1) lo manejen.
            
            # Navegación por Frames (Flechas)
            # Linux/OpenCV suele usar: 81 (Left), 82 (Up), 83 (Right), 84 (Down)
            elif key == 83: # Right Arrow -> Next Frame
                if paused:
                    need_new_frame = True
                
            elif key == 81: # Left Arrow -> Prev Frame
                if paused:
                    current_pos = cap.get(cv2.CAP_PROP_POS_FRAMES)
                    # Retroceder 2 porque al leer avanza 1 (queremos el anterior al actual)
                    # target = current - 1 (actual) - 1 (previo)
                    target_pos = max(0.0, current_pos - 2)
                    cap.set(cv2.CAP_PROP_POS_FRAMES, target_pos)
                    need_new_frame = True

            # Auto-advance si está reproduciendo (key 255 es timeout)
            elif key == 255 and not paused:
                need_new_frame = True
            
            # --- UPDATE FRAME ---
            if need_new_frame:
                success, frame = cap.read()
                if not success:
                    print("Fin del video.")
                    break
            
            # Si no se necesita frame nuevo (ej: tecla random o pausa sin step), 
            # el loop repite y redibuja la misma imagen (o espera input de nuevo)

        cap.release()

    cv2.destroyAllWindows()
    print("✅ Se terminaron los videos de la lista.")

if __name__ == "__main__":
    compare_videos()