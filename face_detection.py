# importing librarys
import cv2
import numpy as npy
import face_recognition as face_rec
# function
def resize(img, size) :
    width = int(img.shape[1]*size)
    height = int(img.shape[0] * size)
    dimension = (width, height)
    return cv2.resize(img, dimension, interpolation= cv2.INTER_AREA)


# img declaration
elonmusk = face_rec.load_image_file('sampe_images\elonmusk.jpg')
elonmusk = cv2.cvtColor(elonmusk, cv2.COLOR_BGR2RGB)
elonmusk = resize(elonmusk, 0.50)
elonmusk_test = face_rec.load_image_file('sampe_images\elonmusk.jpg')
elonmusk_test = resize(elonmusk_test, 0.50)
elonmusk_test = cv2.cvtColor(elonmusk_test, cv2.COLOR_BGR2RGB)

# finding face location

faceLocation_elonmusk = face_rec.face_locations(elonmusk)[0]
encode_elonmusk = face_rec.face_encodings(elonmusk)[0]
cv2.rectangle(elonmusk, (faceLocation_elonmusk[3], faceLocation_elonmusk[0]), (faceLocation_elonmusk[1], faceLocation_elonmusk[2]), (255, 0, 255), 3)


faceLocation_elonmusktest = face_rec.face_locations(elonmusk_test)[0]
encode_elonmusktest = face_rec.face_encodings(elonmusk_test)[0]
cv2.rectangle(elonmusk_test, (faceLocation_elonmusk[3], faceLocation_elonmusk[0]), (faceLocation_elonmusk[1], faceLocation_elonmusk[2]), (255, 0, 255), 3)

results = face_rec.compare_faces([encode_elonmusk], encode_elonmusktest)
print(results)
cv2.putText(elonmusk_test, f'{results}', (50,50), cv2.FONT_HERSHEY_COMPLEX, 1,(0,0,255), 2 )

cv2.imshow('main_img', elonmusk)
cv2.imshow('test_img', elonmusk_test)
cv2.waitKey(0)
cv2.destroyAllWindows()