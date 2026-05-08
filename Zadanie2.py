import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import requests
from io import BytesIO


headers = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                  "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
}

url = "https://upload.wikimedia.org/wikipedia/commons/3/3f/Fronalpstock_big.jpg"

response = requests.get(url, headers=headers)

print("Status:", response.status_code)

if response.status_code != 200:
    raise Exception(f"Nie udało się pobrać obrazu (status {response.status_code})")

img = Image.open(BytesIO(response.content)).convert("RGB")

plt.imshow(img)
plt.axis("off")
plt.title("Wczytane zdjęcie")
plt.show()


img_np = np.array(img)
gray = np.dot(img_np[..., :3], [0.299, 0.587, 0.114])

plt.figure(figsize=(14, 5))

plt.subplot(1, 2, 1)
plt.hist(gray.ravel(), bins=256, color="black")
plt.title("Histogram grayscale")
plt.xlabel("Wartość piksela")
plt.ylabel("Liczba pikseli")

# Histogram RGB
plt.subplot(1, 2, 2)
colors = ["red", "green", "blue"]
for i, col in enumerate(colors):
    plt.hist(img_np[:, :, i].ravel(), bins=256, color=col, alpha=0.5)
plt.title("Histogram RGB")
plt.xlabel("Wartość piksela")
plt.ylabel("Liczba pikseli")

plt.show()


def ocena_jakosci(gray_img):
    hist, _ = np.histogram(gray_img, bins=256, range=(0, 255))

    contrast = gray_img.std()

    q1 = np.quantile(gray_img, 0.01)
    q99 = np.quantile(gray_img, 0.99)
    tonal_range = q99 - q1

    dark_pixels = hist[:10].sum() / hist.sum()
    bright_pixels = hist[-10:].sum() / hist.sum()

    score = 0
    opis = []

    if contrast < 30:
        opis.append("Niski kontrast.")
    else:
        opis.append("Dobry kontrast.")
        score += 1

    if tonal_range < 120:
        opis.append("Mała rozpiętość tonalna.")
    else:
        opis.append("Dobra rozpiętość tonalna.")
        score += 1

    if dark_pixels > 0.15:
        opis.append("Możliwe niedoświetlenie.")
    else:
        score += 1

    if bright_pixels > 0.15:
        opis.append("Możliwe prześwietlenie.")
    else:
        score += 1

    if score == 4:
        final = "Wysoka jakość zdjęcia."
    elif score == 3:
        final = "Dobra jakość zdjęcia."
    elif score == 2:
        final = "Średnia jakość zdjęcia."
    else:
        final = "Niska jakość zdjęcia."

    return final, opis


final, opis = ocena_jakosci(gray)

print(final)
print("\nSzczegóły:")
for o in opis:
    print("-", o)
