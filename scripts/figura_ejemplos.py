# Figura de ejemplos de las cuatro fuentes (laboratorio, aumentado2, aleatorio, natarulis). Solo lectura de imagenes.
from PIL import Image, ImageOps
R = r"D:\mariposa"
base = "20206_02_15_Phoebis_sennae_marcellina_V_N_10"
rutas = [
    R + rf"\dataset_A\Pieridae\Phoebis\sennae\marcellina\{base}.jpg",
    R + rf"\dataset_aumentado2\Pieridae\Phoebis\sennae\marcellina\{base}_aug.jpg",
    R + rf"\dataset_aumentado_aleatorio\Pieridae\Phoebis\sennae\marcellina\{base}_aug.jpg",
    R + r"\natarulis\Pieridae\Phoebis\sennae\2021_01_01_Phoebis_sennae_marcellina_996.jpg",
]
W, H = 480, 360
lienzo = Image.new("RGB", (W * 4 + 30, H), "white")
for i, p in enumerate(rutas):
    im = ImageOps.exif_transpose(Image.open(p).convert("RGB"))
    im = ImageOps.fit(im, (W, H), Image.LANCZOS)
    lienzo.paste(im, (i * (W + 10), 0))
lienzo.save(r"D:\mariposa\ABLACION_YOLO\figuras_articulo\fig_ejemplos_fuentes.jpg", quality=88)
print(lienzo.size)
