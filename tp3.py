import cv2
import numpy as np
from scipy.spatial.distance import euclidean
import os


class FaceVerificationSystem:

    def __init__(self, cascade_path="haarcascade_frontalface_default.xml"):
        """
        Initialisation du détecteur de visage (Viola-Jones)
        """
        if not os.path.exists(cascade_path):
            raise FileNotFoundError("Fichier de cascade introuvable.")
        
        self.face_cascade = cv2.CascadeClassifier(cascade_path)
        self.reference_features = None

    def detect_face(self, image):
        """
        Détection du visage et retour des coordonnées du plus grand visage
        """
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        faces = self.face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(30, 30)
        )

        if len(faces) == 0:
            return None, None

        # Garder le plus grand visage
        largest_face = max(faces, key=lambda rect: rect[2] * rect[3])
        x, y, w, h = largest_face

        face = gray[y:y+h, x:x+w]

        return face, largest_face

    def extract_lbp_features(self, face_image):
        """
        Extraction des caractéristiques LBP (256 bins)
        """
        face_image = cv2.resize(face_image, (128, 128))

        lbp = np.zeros_like(face_image)

        for i in range(1, face_image.shape[0] - 1):
            for j in range(1, face_image.shape[1] - 1):
                center = face_image[i, j]
                binary_string = ''

                # 8 voisins
                neighbors = [
                    face_image[i-1, j-1], face_image[i-1, j], face_image[i-1, j+1],
                    face_image[i, j+1],
                    face_image[i+1, j+1], face_image[i+1, j], face_image[i+1, j-1],
                    face_image[i, j-1]
                ]

                for neighbor in neighbors:
                    binary_string += '1' if neighbor >= center else '0'

                lbp[i, j] = int(binary_string, 2)

        # Histogramme 256 bins
        hist, _ = np.histogram(lbp.ravel(), bins=256, range=(0, 256))

        # Normalisation
        hist = hist.astype("float")
        hist /= (hist.sum() + 1e-6)

        return hist

    def setup_reference(self, image_path):
        """
        Enregistrement du visage de référence
        """
        image = cv2.imread(image_path)

        if image is None:
            raise ValueError("Image de référence introuvable.")

        face, coords = self.detect_face(image)

        if face is None:
            raise ValueError("Aucun visage détecté dans l'image de référence.")

        self.reference_features = self.extract_lbp_features(face)

        return image, coords

    def verify_face(self, image_path, threshold=0.75):
        """
        Vérification du visage test
        """
        if self.reference_features is None:
            raise ValueError("Image de référence non configurée.")

        image = cv2.imread(image_path)

        if image is None:
            raise ValueError("Image test introuvable.")

        face, coords = self.detect_face(image)

        if face is None:
            raise ValueError("Aucun visage détecté dans l'image test.")

        test_features = self.extract_lbp_features(face)

        distance = euclidean(self.reference_features, test_features)

        similarity = 1 - distance

        decision = "Match" if similarity >= threshold else "No Match"

        return similarity, decision, image, coords


# Programme principal

def main():

    reference_image_path = "reference.jpg"
    test_image_path = "test.jpg"

    system = FaceVerificationSystem()

    print("Configuration de l'image de référence...")
    ref_image, ref_coords = system.setup_reference(reference_image_path)

    print("Vérification de l'image test...")
    similarity, decision, test_image, test_coords = system.verify_face(test_image_path)

    print(f"Similarité : {similarity:.4f}")
    print(f"Décision : {decision}")

    # Affichage résultats

    if ref_coords is not None:
        x, y, w, h = ref_coords
        cv2.rectangle(ref_image, (x, y), (x+w, y+h), (0, 255, 0), 2)

    if test_coords is not None:
        x, y, w, h = test_coords
        color = (0, 255, 0) if decision == "Match" else (0, 0, 255)
        cv2.rectangle(test_image, (x, y), (x+w, y+h), color, 2)
        cv2.putText(test_image, decision, (x, y-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)

    cv2.imshow("Reference", ref_image)
    cv2.imshow("Test", test_image)

    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()