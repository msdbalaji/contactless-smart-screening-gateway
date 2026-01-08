import cv2
from .config import CAMERA_INDEX
def scan_once_from_camera():
    cap = cv2.VideoCapture(CAMERA_INDEX); detector = cv2.QRCodeDetector()
    print('Show QR to camera. Press q to quit.')
    while True:
        ret, frame = cap.read()
        if not ret: break
        data, pts, _ = detector.detectAndDecode(frame)
        if pts is not None:
            pts = pts[0].astype(int)
            for i in range(len(pts)):
                cv2.line(frame, tuple(pts[i]), tuple(pts[(i+1)%len(pts)]), (0,255,0), 2)
        if data:
            for i,line in enumerate(data.split('\n')):
                cv2.putText(frame, line, (10,30+i*25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)
        cv2.imshow('QR Scanner', frame)
        if cv2.waitKey(1) & 0xFF == ord('q'): break
    cap.release(); cv2.destroyAllWindows()
if __name__=='__main__': scan_once_from_camera()
