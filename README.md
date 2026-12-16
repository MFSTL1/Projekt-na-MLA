# Projekt-na-MLA
W tym projekcie zajmiemy się tworzenie oprogramowania do interpretacji znaków migowych
Skład zespołu:
Bartłomiej Piłot
Ilia Hutchenko
Łukasz Spałek
Dominika Wiśniewska

Instrukcja obsługi:
Zainstaluj Python w wersji 3.14
uruchom skrypt z pliku /.venv/Scripts/activate
Pobierz potrzebne zależności przy pomocy komendy pip install -r requirements.txt w głównym katalogu
Uruchom main.py przy pomocy Microsoft Visual Studio Code, wciskając przycisk Run Python File
lub
wykonaj kolejno następujące komendy w wierszu poleceń:

python main.py extract --input Dataset --output extDataset.npz

python main.py train --input extDataset.npz --output models/sign_classifier.joblib

python main.py --path models/sign_classifier.joblib

Następnie w górnym panelu okna programu wybierz opcję Webcam i wciśnij start lub wybierz opcję Video file, wybierz plik wideo i wciśnij przycisk start na dole okna

Żeby zatrzymać przetwarzanie wciśnij przycisk stop

Żeby wyczyścić przechwycone litery wciśnij clear

Wybierz lub odhacz Show cleaned prediction żeby usunąć lub przywrócić procent prawdopodobieństwa klasyfikacji danego gestu\

W polu detection delay możesz wybrać długość okresu wykrywania znaku przed transkrypcją.

Żeby wyjść wciśnij q lub przycisk X na górze ekranu