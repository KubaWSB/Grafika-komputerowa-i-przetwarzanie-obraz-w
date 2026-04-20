import cv2
import matplotlib.pyplot as plt

obraz = cv2.imread("Citrons_NICE_2003.jpg")

obraz = cv2.cvtColor(obraz, cv2.COLOR_BGR2RGB)

plt.figure(figsize=(8, 6))
plt.imshow(obraz)
plt.title("Oryginalny obraz")
plt.show()


height, width = obraz.shape[:2]
obraz_pomniejszony = cv2.resize(obraz, (width // 2, height // 2))


obraz_szary = cv2.cvtColor(obraz_pomniejszony, cv2.COLOR_RGB2GRAY)


obraz_obrocony = cv2.rotate(obraz_szary, cv2.ROTATE_90_CLOCKWISE)


plt.figure(figsize=(8, 6))
plt.imshow(obraz_obrocony, cmap="gray")
plt.title("Obraz po zmniejszeniu, grayscale i obrocie o 90°")
plt.show()


print("Macierz obrazu (tablica liczb):")
print(obraz_obrocony)
