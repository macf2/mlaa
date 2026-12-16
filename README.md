## How to run

### 1. Install

```
git clone https://github.com/macf2/mlaa.git
cd mlaa
python -m venv venv
venv\Scripts\activate             
pip install -r requirements.txt
```

### 2. Get the data

Download the dataset from OneDrive: 
https://uvmoffice-my.sharepoint.com/:f:/g/personal/cfarrel4_uvm_edu/IgCczxV9zpU-T4Dgnu0XlFncAdEwolh9-xLjHRrkjKA17ho?e=0Ewmly


This link is valid for anyone inside UVM.

Unzip it so the scene folders sit directly in `mlaa/data/`:

```
data/
  <scene>/              
    <video>/            
      native/0000.png   
      ssaa/0000.png     
      jittered/0000.png 
      motion/0000.npy   
      jitter.json       
```

### 3. Part 1

```
cd part1
python baseline.py        runs the logistic regression
python cnn.py             runs the CNN
```

### 4. Part 2

```
cd ../part2
python taa.py             runs No AA and Simple TAA
python neural_taa.py      runs Neural TAA
```

You can find results in the results.json folder
