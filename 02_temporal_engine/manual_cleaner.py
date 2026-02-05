import os
import re
import shutil
import sys
from glob import glob

import cv2

# --- CONFIGURACIÓN ---
BASE_DIR = "data/clean" 
TARGET_SUBDIR = "train/shoplifting" 
FILE_PATTERN = "3-supermarket-ccv-clips*" 
SCALE_FACTOR = 3.0  # Multiplica el tamaño del video por 3 (para verlo grande)

# Colores (B, G, R)
COLOR_KEEP = (0, 255, 0)      # Verde
COLOR_MOVE = (255, 255, 0)    # Cyan/Celeste
COLOR_DELETE = (0, 0, 255)    # Rojo
COLOR_PENDING = (200, 200, 200) # Gris

def natural_sort_key(s):
    return [int(text) if text.isdigit() else text.lower()
            for text in re.split('([0-9]+)', s)]

def apply_changes(files, decisions):
    """Ejecuta los movimientos físicos de archivos al final."""
    print("\n" + "="*60)
    print("💾 GUARDANDO CAMBIOS Y MOVIENDO ARCHIVOS...")
    print("="*60)
    
    count_moved = 0
    count_deleted = 0
    
    for file_path in files:
        action = decisions.get(file_path, "keep") # Default keep
        
        if action == "keep":
            continue # No hacer nada
            
        path_parts = file_path.split(os.sep)
        filename = path_parts[-1]
        split = path_parts[-3] # 'train' o 'test'
        
        if action == "delete":
            try:
                os.remove(file_path)
                print(f"🗑️ BORRADO: {filename}")
                count_deleted += 1
            except Exception as e:
                print(f"Error borrando {filename}: {e}")
                
        elif action == "normal":
            # Mover a la carpeta 'normal'
            new_dir = os.path.join(BASE_DIR, split, "normal")
            os.makedirs(new_dir, exist_ok=True)
            dst_path = os.path.join(new_dir, filename)
            try:
                shutil.move(file_path, dst_path)
                print(f"➡️ MOVIDO A NORMAL: {filename}")
                count_moved += 1
            except Exception as e:
                print(f"Error moviendo {filename}: {e}")

    print("-" * 60)
    print(f"✅ PROCESO FINALIZADO.")
    print(f"   - Movidos a Normal: {count_moved}")
    print(f"   - Borrados: {count_deleted}")

def main():
    search_path = os.path.join(BASE_DIR, TARGET_SUBDIR, FILE_PATTERN)
    files = glob(search_path)
    files.sort(key=natural_sort_key)
    
    if not files:
        print("❌ No se encontraron archivos.")
        return

    # Diccionario para guardar decisiones TEMPORALES
    # Keys: file_path, Values: 'keep', 'normal', 'delete'
    decisions = {f: "keep" for f in files} 
    
    current_idx = 0
    total_files = len(files)
    
    print(f"Iniciando revisión de {total_files} videos.")
    print("NADA SE MOVERÁ HASTA QUE PRESIONES [ENTER] O [Q] Y CONFIRMES.")

    while True:
        if current_idx < 0: current_idx = 0
        if current_idx >= total_files: current_idx = total_files - 1
        
        file_path = files[current_idx]
        filename = os.path.basename(file_path)
        cap = cv2.VideoCapture(file_path)
        
        # Loop de reproducción del video actual
        while True:
            ret, frame = cap.read()
            if not ret:
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                continue
            
            # --- 1. ZOOM (Resize) ---
            h, w = frame.shape[:2]
            new_dim = (int(w * SCALE_FACTOR), int(h * SCALE_FACTOR))
            frame_big = cv2.resize(frame, new_dim, interpolation=cv2.INTER_NEAREST)
            
            # --- 2. DIBUJAR ESTADO ---
            current_status = decisions[file_path]
            
            if current_status == "keep":
                status_text = "SE QUEDA (ROBO)"
                color = COLOR_KEEP
            elif current_status == "normal":
                status_text = "MOVER A NORMAL"
                color = COLOR_MOVE
            elif current_status == "delete":
                status_text = "BORRAR"
                color = COLOR_DELETE
            
            # Barra de info superior
            cv2.rectangle(frame_big, (0, 0), (new_dim[0], 40), (50, 50, 50), -1)
            cv2.putText(frame_big, f"Video {current_idx+1}/{total_files}: {filename}", (10, 25), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

            # Barra de estado inferior
            cv2.rectangle(frame_big, (0, new_dim[1]-50), (new_dim[0], new_dim[1]), (0,0,0), -1)
            cv2.putText(frame_big, f"ESTADO: {status_text}", (10, new_dim[1]-15), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

            # Instrucciones
            cv2.putText(frame_big, "[S]Robo [N]Normal [D]Borrar | [<-]Atras [->]Sig | [ENTER]Guardar", 
                        (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

            cv2.imshow("Reviewer V3 (Zoom)", frame_big)
            
            key = cv2.waitKey(30) & 0xFF
            
            # --- NAVEGACIÓN Y DECISIÓN ---
            if key == ord('s'):
                decisions[file_path] = "keep"
                current_idx += 1 # Auto avance
                break
            elif key == ord('n'):
                decisions[file_path] = "normal"
                current_idx += 1 # Auto avance
                break
            elif key == ord('d'):
                decisions[file_path] = "delete"
                current_idx += 1 # Auto avance
                break
            elif key == 81 or key == 2: # Flecha Izquierda (Left Arrow)
                current_idx -= 1
                break
            elif key == 83 or key == 3: # Flecha Derecha (Right Arrow)
                current_idx += 1
                break
            elif key == ord('b'): # Back manual
                current_idx -= 1
                break
            elif key == 13: # ENTER (Guardar y Salir)
                cap.release()
                cv2.destroyAllWindows()
                apply_changes(files, decisions)
                return
            elif key == ord('q') or key == 27: # Q o ESC
                cap.release()
                cv2.destroyAllWindows()
                print("⚠️ Saliste sin guardar cambios.")
                # Opcional: preguntar si quiere guardar
                resp = input("¿Quieres aplicar los cambios realizados antes de salir? (s/n): ")
                if resp.lower() == 's':
                    apply_changes(files, decisions)
                return

        cap.release()

if __name__ == "__main__":
    main()