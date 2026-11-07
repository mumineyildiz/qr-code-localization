#************************************************#
import cv2 as cv
import numpy as np
import imutils
import pyzbar.pyzbar as pyzbar
from pyzbar.pyzbar import decode
import pyzbar.pyzbar
import time
import pyzbar
import Aiphile
import time

cap= cv.VideoCapture(0)  
  
#ref_point = []
#click= False
points = ()
#_, frame = cap.read()
lk_param = dict(winSize= (20, 20), maxLevel=4, criteria = (cv.TERM_CRITERIA_EPS | cv.TERM_CRITERIA_COUNT ,10,0.01))
    
#points_selected = False
#points =[()]
#old_points= np.array([[]])
qr_detected= False
frame_counter=0
starting_time = time.time()

def detectQRdecode(image):
    gray=cv.cvtColor(image, cv.COLOR_BGR2GRAY)
    objectQRcode = pyzbar.pyzbar.decode(gray)
    hulls = []
    for obDecoded in objectQRcode:
        x, y, w, h= obDecoded.rect
        
        points = obDecoded.polygon
        if len(points)>4:
            hull = cv.convexHull(np.array([points for points in points],dtype=np.float32))
            hull = list(map(tuple, np.squeeze(hull)))
        else:
            hull = points
        hulls.append(hull)

        # QR kodundaki veriyi ekrana yazdır
        qr_data = obDecoded.data.decode('utf-8')
        print(f"QR Kodu Verisi: {qr_data}")
        
        return hull
    # QR kodların sayısını ve okunma süresini ekrana yazdır
    num_qr_codes = len(objectQRcode)
    # print("Detected QR Codes:", num_qr_codes)
    
    if num_qr_codes > 0:
        elapsed_time = time.time() - start_time
        print("Elapsed Time (seconds):", elapsed_time)
        cv.putText( frame, f'saniye: {str(elapsed_time)}', (60, 100), cv.FONT_HERSHEY_COMPLEX, 0.5, (180,105,255), 1) #fps yazısının özellikleri, f'FPS: {int(fps)}' fps değerini tam sayı yazdırmak için

while True:
    frame_counter +=1
    ret, frame = cap.read()
    old_gray=cv.cvtColor(frame, cv.COLOR_BGR2GRAY)

    start_time = time.time()
    img = frame.copy()
    
    cv.imshow("old frame" , old_gray)
    # cv.imshow("img", img)
    clone = frame.copy()
    gray_frame = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
    
    # Görüntüyü gri tonlamalıya dönüştür
    blurred = cv.medianBlur(frame, 5)
    blurred2 = cv.GaussianBlur(frame, (5, 5), 0) 
    gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
    
    hull_points = detectQRdecode(frame)
    stop_code = False
    
    if hull_points:
        pt1, pt2, pt3, pt4 = hull_points
        qr_detected = True
        stop_code = True
        old_points = np.array([pt1, pt2, pt3, pt4],dtype=np.float32)
        frame=Aiphile.fill_poly_trans(frame, hull_points, (255, 0, 255), 0.4)
        Aiphile.text_with_background(frame, f"detection: Pyzbar", (30,60),scaling=0.5, color=(255, 0, 0) )
        
        cv.circle(frame, pt1, 3, (0,0,255), 3)
        cv.circle(frame, pt2, 3, (255,0,0), 3)
        cv.circle(frame, pt1, 3, (255,0,0), 3)
        cv.circle(frame, pt1, 3, (255,0,0), 3)
  
    if qr_detected and stop_code==False:
        new_points, status, error= cv.calcOpticalFlowPyrLK(old_gray, gray_frame, old_points, None,**lk_param)
        old_points = new_points
        new_points = new_points.astype(int)
        frame= Aiphile.fill_poly_trans(frame, new_points, (255,0,0), 0.4)
        Aiphile.text_with_background(frame, f"detection: optical flow", (30,60),scaling=0.5,color=(255,255,0))
        cv.circle(frame, (new_points[0]),3, (255,0,0),2)
        cv.imshow("img", frame)
    
    a=detectQRdecode(frame)
    if a:    
        t1, t2, t3, t4 = a
        qr_detected =True
        stop_code = True
        new_points, status, error= cv.calcOpticalFlowPyrLK(old_gray, gray_frame, old_points, None,**lk_param)
        old_points = np.array([t1, t2, t3, t4],dtype=np.float32)
        new_points = new_points.astype(int)
        frame= Aiphile.fill_poly_trans(frame, a, (255,0,0), 0.4)
        Aiphile.text_with_background(frame, f"detection: optical flow", (30,60),scaling=0.5,color=(255,255,0))
        cv.circle(frame, (new_points[0]),3, (255,0,0),2)
        cv.imshow("img", frame)

    old_gray = gray_frame.copy()  
    key = cv.waitKey(1)
    
    # ROI belirle
    roi=np.float32(gray)
    roi = gray[0:650, 0:650]  # Örnek bir ROI seçimi, ihtiyaca göre ayarlayın

    # Adaptif eşikleme uygula
    adaptive_thresh = cv.adaptiveThreshold(roi, 255, cv.ADAPTIVE_THRESH_GAUSSIAN_C, cv.THRESH_BINARY, 11, 2)

    # Köşeleri tespit etmek için Harris köşe tespitini uygula
    dst = cv.cornerHarris(roi,3, 5, 0.01)

    # Köşelerin çıkarılması
    corners = np.argwhere(dst > 0.01 * dst.max())

    # Köşeleri dörtgen olarak çiz
    for corner in corners:
        x, y = corner.ravel()
        cv.circle(frame, (y, x), 3, (0, 255, 0), -1)  # ROI'nin orijinal görüntüdeki konumunu ayarla

    # Köşeleri sırala (sol üst, sağ üst, sağ alt, sol alt)
    corners = sorted(corners, key=lambda x: x[0] + x[1])
    
    if len(corners) >= 4:
        pts1 = np.float32([corners[0], corners[1], corners[2], corners[3]])
        # Köşeleri sıralamaya devam edin ve perspektif dönüşümü uygulayın
    else:
        print("Köşe sayısı yetersiz!")

    # Perspektif dönüşümü için referans noktaları belirle
    height, width = frame.shape[:2]
    pts1 = np.float32([corners[0], corners[1], corners[2], corners[3]])
    pts2 = np.float32([[0, 0], [width, 0], [width, height], [0, height]])

    # Perspektif dönüşüm matrisini hesapla
    M = cv.getPerspectiveTransform(pts1, pts2)

    # Perspektif düzeltmeyi uygula
    warped_img = cv.warpPerspective(frame, M, (width, height))

    # QR kodlarını bulq
    decoded_objects = pyzbar.pyzbar.decode(roi)
    for obj in decoded_objects:
        print("Data:", obj.data.decode('utf-8'))
        # QR kodunun çevresini çiz
        cv.rectangle(frame, (obj.rect.left, obj.rect.top), (obj.rect.left + obj.rect.width, obj.rect.top + obj.rect.height), (0, 255, 0), 2)

    for barcode in decode(frame):
        myData= barcode.data.decode('utf-8') #UTF-8 kodlama stilinde, farklı kod birimlerinden meydana gelecek biçimde iki tabanına dönüştürülür. 
        print(myData)
        smaller_frame=cv.resize(frame, (0,0), fx=0.5, fy=0.5)
        
        pts1=np.array([barcode.polygon],np.int32) 
        pts1=pts1.reshape((-1,1,2))
        cv.polylines(frame, [pts1], True, (255,0,255), 3)
        pts2=barcode.rect
        cv.putText(frame, myData, (pts2[0],pts2[1]),cv.FONT_HERSHEY_SIMPLEX,0.9,(255,0,0),2)
        
    # QR kodların sayısını ve okunma süresini ekrana yazdır
    num_qr_codes = len(decoded_objects)
    # print("Detected QR Codes:", num_qr_codes)
    
    if num_qr_codes > 0:
        elapsed_time = time.time() - start_time
        print("Elapsed Time (seconds):", elapsed_time)
        cv.putText( frame, f'saniye: {str(elapsed_time)}', (40, 50), cv.FONT_HERSHEY_COMPLEX, 0.5, (180,105,255), 1) #fps yazısının özellikleri, f'FPS: {int(fps)}' fps değerini tam sayı yazdırmak için
    
    if key ==ord("s"):
        cv.imwrite(f'reference_img/ref_img/{frame_counter}.png', img)
        
    if key == ord("q"):
        break
    fps = frame_counter/(time.time()-starting_time)
    Aiphile.text_with_background(frame, f'FPS: {round(fps,1)}',(30,40),scaling=0.6)
    
    # cv.imshow("img", img)
    cv.imshow("img",frame)
cv.destroyAllWindows()
cap.release()
