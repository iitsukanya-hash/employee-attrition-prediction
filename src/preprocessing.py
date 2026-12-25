from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler,OrdinalEncoder,OneHotEncoder
from imblearn.over_sampling import SMOTENC
from sklearn.compose import ColumnTransformer
def split_features(df):
    X=df.drop('Attrition',axis=1)
    y=df['Attrition']
    return X,y
def split_data(X,y):
    X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=42,stratify=y)
    return X_train,X_test,y_train,y_test
def create_preprocessor(X):
    numerical_features=X.select_dtypes(include='number').columns
    categorical_features=X.select_dtypes(include='object').columns
    categorical_positions=list(
        range(len(numerical_features),len(numerical_features)+len(categorical_features)
               )
    )
    preprocessor=ColumnTransformer(
        transformers=[
            ('num',StandardScaler(),numerical_features),
            ('cat',OrdinalEncoder(handle_unknown='use_encoded_value',unknown_value=-1),categorical_features)
        ]
    )
    return preprocessor,categorical_positions

def encode_categorical_data(categorical_positions):
    encoder=ColumnTransformer(
        transformers=[
            ('cat',OneHotEncoder(handle_unknown='ignore'),
             categorical_positions)
             ],remainder='passthrough'
    )
    return encoder





