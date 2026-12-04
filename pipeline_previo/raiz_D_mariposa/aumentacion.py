import random
from pathlib import Path
import numpy as np
import cv2
from PIL import Image, ImageFilter, ImageEnhance
from rembg import remove

# --- Configuración de Rutas ---
CARPETA_DATASET = Path("dataset_A")
CARPETA_FONDOS = Path("fondos_nuevos")
CARPETA_SALIDA = Path("dataset_aumentado_aleatorio")

def limpiar_borde_adaptativo(img_rgba):
    """ Detecta el tamaño del espécimen y ajusta la limpieza del borde. """
    np_img = np.array(img_rgba)
    r, g, b, alpha = cv2.split(np_img)
    
    area_pixeles = np.count_nonzero(alpha > 50)
    
    # Si la mariposa es delgada/pequeña eroga 1px, si es grande eroga 2px
    px_erosion = 1 if area_pixeles < 150000 else 2
    
    kernel = np.ones((px_erosion, px_erosion), np.uint8)
    alpha_erodido = cv2.erode(alpha, kernel, iterations=1)
    alpha_suave = cv2.GaussianBlur(alpha_erodido, (3, 3), 0.2)
    
    np_img[:, :, 3] = alpha_suave
    return Image.fromarray(np_img)

def transferir_temperatura_color(img_mariposa_rgba, img_fondo_rgba):
    """ Armoniza el tono de la mariposa con el fondo usando el espacio LAB. """
    mariposa_rgb = np.array(img_mariposa_rgba.convert("RGB"))
    fondo_rgb = np.array(img_fondo_rgba.convert("RGB"))
    
    mariposa_lab = cv2.cvtColor(mariposa_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    fondo_lab = cv2.cvtColor(fondo_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)

    l_mean_f, a_mean_f, b_mean_f = cv2.mean(fondo_lab)[:3]
    l_mean_m, a_mean_m, b_mean_m = cv2.mean(mariposa_lab)[:3]

    mariposa_lab[:, :, 1] += (a_mean_f - a_mean_m) * 0.15
    mariposa_lab[:, :, 2] += (b_mean_f - b_mean_m) * 0.15

    mariposa_lab = np.clip(mariposa_lab, 0, 255).astype(np.uint8)
    mariposa_armonizada = cv2.cvtColor(mariposa_lab, cv2.COLOR_LAB2RGB)

    img_final = Image.fromarray(mariposa_armonizada).convert("RGBA")
    img_final.putalpha(img_mariposa_rgba.split()[3])
    
    return img_final

def generar_composicion_adaptativa(ruta_mariposa, ruta_fondo):
    img_mariposa = Image.open(ruta_mariposa).convert("RGBA")
    img_fondo = Image.open(ruta_fondo).convert("RGBA").resize((1024, 768))
    ancho_fondo, alto_fondo = img_fondo.size

    # 1. Segmentación y limpieza adaptativa
    mariposa_cut = remove(img_mariposa) # modelo de segmentación tipo U²-Net
    mariposa_limpia = limpiar_borde_adaptativo(mariposa_cut)

    # 2. Escala proporcional
    factor_escala = random.uniform(0.20, 0.70)
    nuevo_ancho = int(ancho_fondo * factor_escala)
    proporcion = nuevo_ancho / float(mariposa_limpia.size[0])
    nuevo_alto = int(float(mariposa_limpia.size[1]) * proporcion)
    # Que nunca se salga del fondo (sin recortar la mariposa)
    max_alto = int(alto_fondo * 0.95)
    if nuevo_alto > max_alto:
        nuevo_ancho = int(nuevo_ancho * max_alto / nuevo_alto)
        nuevo_alto = max_alto

    mariposa_scaled = mariposa_limpia.resize((nuevo_ancho, nuevo_alto), Image.Resampling.LANCZOS)

    # 3. Armonización cromática
    mariposa_armonizada = transferir_temperatura_color(mariposa_scaled, img_fondo)

    # 4. Desenfoque de fondo controlado
    fondo_blur = img_fondo.filter(ImageFilter.GaussianBlur(radius=0.5))

    # 5. Sombra proporcional
    offset_x = int(nuevo_ancho * 0.02) + 2
    offset_y = int(nuevo_alto * 0.03) + 3
    radio_sombra = max(3, int(nuevo_ancho * 0.015))

    # Posición aleatoria en cualquier zona del fondo, con margen mínimo
    margen = 10
    pos_x = random.randint(margen, max(margen, ancho_fondo - nuevo_ancho - margen))
    pos_y = random.randint(margen, max(margen, alto_fondo - nuevo_alto - margen))

    sombra = Image.new("RGBA", (ancho_fondo, alto_fondo), (0, 0, 0, 0))
    alpha_mariposa = mariposa_armonizada.split()[3]
    
    sombra_mask = alpha_mariposa.filter(ImageFilter.GaussianBlur(radius=radio_sombra))
    sombra_mask = sombra_mask.point(lambda p: int(p * 0.25))
    
    sombra.paste((10, 15, 10, 255), (pos_x + offset_x, pos_y + offset_y), sombra_mask)

    # 6. Composición final
    resultado = Image.alpha_composite(fondo_blur, sombra)
    capa_mariposa = Image.new("RGBA", (ancho_fondo, alto_fondo), (0, 0, 0, 0))
    capa_mariposa.paste(mariposa_armonizada, (pos_x, pos_y), mariposa_armonizada)
    
    final = Image.alpha_composite(resultado, capa_mariposa)
    return final.convert("RGB")

def procesar_dataset_masivo():
    lista_fondos = list(CARPETA_FONDOS.glob("*.jpg")) + list(CARPETA_FONDOS.glob("*.png"))
    
    if not lista_fondos:
        print("❌ ERROR: No hay fondos cargados en la carpeta 'fondos_nuevos'.")
        return

    fotos_mariposas = list(set(CARPETA_DATASET.rglob("*.jpg")) | set(CARPETA_DATASET.rglob("*.JPG")))
    total = len(fotos_mariposas)
    
    print(f"🚀 Iniciando aumentación para {total} imágenes...")

    guardadas = 0
    for idx, ruta_foto in enumerate(fotos_mariposas, 1):
        ruta_relativa = ruta_foto.relative_to(CARPETA_DATASET)
        destino_dir = CARPETA_SALIDA / ruta_relativa.parent
        destino_dir.mkdir(parents=True, exist_ok=True)

        fondo_elegido = random.choice(lista_fondos)
        
        try:
            img_final = generar_composicion_adaptativa(ruta_foto, fondo_elegido)
            ruta_destino = destino_dir / f"{ruta_foto.stem}_aug.jpg"
            img_final.save(ruta_destino, "JPEG", quality=95)
            guardadas += 1
            print(f"✅ [{idx}/{total}] Guardada: {ruta_destino.name}")
        except Exception as e:
            print(f"⚠️ Error en {ruta_foto.name}: {e}")

    print("\n" + "="*40)
    print(f"🎉 Proceso finalizado. Total guardado: {guardadas}/{total} imágenes.")
    print("="*40)

if __name__ == "__main__":
    procesar_dataset_masivo()