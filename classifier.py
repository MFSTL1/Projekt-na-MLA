import mediapipe as mp
import cv2
import time
import multiprocessing
from multiprocessing.synchronize import Event
import queue



#UWAGA ZAMIAST DATASETU V2 MA BYĆ NASZ DATASET

stop_event = multiprocessing.Event() # thread do zatrzymywania przechwytywania obrazu
inputFrameQueue = multiprocessing.Queue(maxsize=4)
path = "./images"
def imageLoader(fileName, path): # obsługa zdjęć z plików obrazu
    fullPath = path+"/"+fileName
    image = cv2.imread(fullPath, cv2.IMREAD_COLOR) # alternatywnie cv2.IMREAD_COLOR
    return image

#todo, osobny wątek?
def videoLoader(fileName, path,stop_event: Event, inputFrameQueue): #obsługa plików video, które nie są strumieniem na żywo z kamery
    fullPath = path+"/"+fileName
    video = cv2.VideoCapture(fullPath)
    if (video.isOpened() == False):
        print("Error opening the video file")
        return 0
    fps = video.get(5)
    while(video.isOpened() and not stop_event.is_set()):
        # vid_capture.read() methods returns a tuple, first element is a bool
        # and the second is frame
        ret, frame = video.read()
        if ret == True:
            cv2.imshow('Frame',frame)
            # 20 is in milliseconds, try to increase the value, say 50 and observe
            inputFrameQueue.put(frame)
            key = cv2.waitKey(20)
            if key == ord('q') or stop_event.is_set():
                break
 
    # Release the video capture object
    video.release()
    cv2.destroyAllWindows()
    

# uwaga videostreamHandler jest główną metodą pod obsługę rzeczy związanych video na żywo
# klasyfikacja z video będzie działałą na podstawie videoStreamHandler
def videoStreamHandler( stop_event: Event,inputFrameQueue): # + fileName do pliku video??
    capture = cv2.VideoCapture(0)
    if(capture.isOpened()):
        #frame_width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        #frame_height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        # ograniczenie do danych, sprawdzić czy nie ucina tylko do lewego górnego rogu
        frame_width = 640
        frame_height = 480
        previousTime = 0
        currentTime = 0
        capture.set(cv2.CAP_PROP_FPS, 20) # 20fps czyli +- 40ms między klatkami
        #capture.set(cv2.CAP_PROP_FRAME_HEIGHT, frame_height)
        #capture.set(cv2.CAP_PROP_FRAME_WIDTH, frame_width)
        BaseOptions = mp.tasks.BaseOptions
        HolisticLandmarker = mp.tasks.vision.HolisticLandmarker
        HolisticLandmarkerOptions = mp.tasks.vision.HolisticLandmarkerOptions
        VisionRunningMode = mp.tasks.vision.RunningMode

        options = HolisticLandmarkerOptions(
            base_options=BaseOptions(
                model_asset_path="holistic_landmarker.task"
            ),
            running_mode=VisionRunningMode.VIDEO,
            min_face_detection_confidence=0.5,
            min_pose_detection_confidence=0.5
        )

        holistic_model = HolisticLandmarker.create_from_options(options)
        
        while capture.isOpened():
            # capture frame by frame
            
            # Initializing the drawing utils for drawing the facial landmarks on image
            mp_drawing = mp.tasks.vision.drawing_utils
            ret, frame = capture.read()

            # resizing the frame for better view
            frame = cv2.resize(frame, (800, 600))

            # Converting the from BGR to RGB
            image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=image
            )

            timestamp_ms = int(time.monotonic() * 1000)

            results = holistic_model.detect_for_video(
                mp_image,
                timestamp_ms
            )

            # Converting back the RGB image to BGR
            # rozróżnienie lewa i prawa ręka??
            image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
            mp_drawing.draw_landmarks(
                image,
                results.right_hand_landmarks,
                mp.tasks.vision.HandLandmarksConnections.HAND_CONNECTIONS
            )

            mp_drawing.draw_landmarks(
                image,
                results.left_hand_landmarks,
                mp.tasks.vision.HandLandmarksConnections.HAND_CONNECTIONS
            )
            currentTime = time.time()
            fps = 1 / (currentTime-previousTime)
            previousTime = currentTime
            
            # Displaying FPS on the image
            cv2.putText(image, str(int(fps))+" FPS", (10, 70), cv2.FONT_HERSHEY_COMPLEX, 1, (0,255,0), 2)

            # Display the resulting image
            cv2.imshow("Hand Landmarks", image)
            inputFrameQueue.put(image)

            # Enter key 'q' to break the loop
            if cv2.waitKey(5) & 0xFF == ord('q') or  stop_event.is_set():
                break

        # When all the process is done
        # Release the capture and destroy all windows
    else:
        print("Cannot connect to camera")
    capture.release()
    cv2.destroyAllWindows()
    stop_event.set()
            
    

    #zapisywanie video
    """ fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter('output.mp4', fourcc, 20.0, (frame_width, frame_height))

    while True:
        ret, frame = capture.read()

        # Write the frame to the output file
        out.write(frame)

        # Display the captured frame
        cv2.imshow('capture', frame)

        # Press 'q' to exit the loop
        if cv2.waitKey(1) == ord('q') or stop_event.is_set(): # lub stop_event, zatrzymujemy screen capture
            break """

    # Release the capture and writer objects
    
class klasyfikator(): #tutaj trenowanie i klasyfikacja osobno od pobierania obrazu
    def __init__(self, stop_event:Event):
        self.stop_event =stop_event
    def train(self):
        return 0

    def classificatorWorker(self, stop_event: Event, inputFrameQueue): #obsługuje pętlę wykrywania i klasyfikacji na podstawie obrazu
        while not stop_event.is_set():
            try:
                frame = inputFrameQueue.get()
            except queue.Empty:
                continue
            if(frame is None):
                break
            print(
                "Frame received successfully:",
                frame.shape
            )

            #dalej przetwarzamy klatkę
        stop_event.set()


def handler():
    #handler obsługuje wątki i jest wywoływany w main
    #p1 jako nasz główny proces + klasyfikator, p2 jako przechwytywanie obrazu z kamery
    newKlasyfikator = klasyfikator(stop_event)
    p1 = multiprocessing.Process(target=newKlasyfikator.classificatorWorker, args=(stop_event,inputFrameQueue))
    p2 = multiprocessing.Process(target=videoStreamHandler, args=(stop_event,inputFrameQueue))
    #p3 = multiprocessing.Process(target=videoLoader,args=("video1.mp4", "./", stop_event,inputFrameQueue)) w przypadku kiedy wybieramy video
    p1.start()
    p2.start()
    p1.join()
    p2.join()


