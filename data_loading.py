#importing dataset
import pandas as pd

from sklearn.preprocessing import LabelEncoder



def load_preprocessed_data(path):
    data_filename = path
    df = pd.read_csv(data_filename)
    encoder = LabelEncoder()
    df['Gender'] = encoder.fit_transform(df['Gender'])
    columns_to_drop = ['Surname','Geography']
    df =df.drop(columns_to_drop,axis=1)
    x=df.drop(['Exited'],axis=1)
    y= df['Exited']
    x.drop(columns=['RowNumber','CustomerId',], inplace=True)
    return x, y
