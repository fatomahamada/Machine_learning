# Machine Learning Project

## Datasets:

### Part A: Numerical Data 
uploaded in the part_a_numerical

### Part B: Image Data **Flowers Recognition Dataset**  
https://www.kaggle.com/datasets/alxmamaev/flowers-recognition
images dataset folder should be renamed as 'dataset' and inserted in the part_b_images

### Part C: Text data **SMS Spam Collection Dataset**
https://www.kaggle.com/datasets/uciml/sms-spam-collection-dataset


## Installation

1. Install **Python 3.10 or newer**.
2. (Recommended) Create and activate a virtual environment from the project folder:

   ```bash
   python -m venv .venv
   ```

   - Windows: `.venv\Scripts\activate`
3. Install the required libraries:

   ```bash
   pip install -r requirements.txt
   ```


## Running the Notebooks

1. Start Jupyter from the project folder:

```bash
jupyter notebook
```
2. Open each notebook from its own folder 
3. Run preprocessing first then the models one by one (since theres models relate to others)

Make sure the dataset is placed in right folders as the one showing in this github before running the preprocessing notebooks.


## Launching the GUI

1. The GUI loads the saved models, so **run all the notebooks above first**.

The GUI looks for most model files in `models/`

2. Run the file immediately after running notebooks OR 

#### Start the GUI

From the project folder:

```bash
cd gui
python app.py
```
in terminal


# Team Number/Row: 19
## Team Members:


| ID | Name | Role |
|---|---|---|
| 212401306 | ﻣﺮﻳﻢ ﻃﺎرق ﻋﺒﺪاﻟﻌﻈﻴﻢ أﻣﻴن | GUI + KNN (numerical) |
| 212401207 | ﻓﺎﻃﻤﻪ ﺣﻤﺎده ﻗﺎﺳﻢ أﺑﻮ اﻟﺴﻌﻮد |Preprocessing + Linear Regression numericaln |
| 212401308 | مريم عماد فرج عبدالواحد | (Image) Preprocessing + Logistic Regression |
| 212400166 | اميرة عمر عطية السيد عبدالخالق | (Image)  Kmeans + KNN Classifier. |
| 212400146 | اسماء رمضان احمد رجب | (Text) Preprocessing + Logistic Regression  | 
| 212400833 | ندي احمد مصطفي | (Text) Linear SVM. | 




