import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

def load_pamap2(dir='../../dataset/PAMAP2/PAMAP2_Dataset/Protocol',
                seq_length=100,
                included_class= None,
                second=2,
                overlap_rate=0.0,
                get_label='avg'):
    
    def generate_three_IMU(name):
        x = name +'_x'
        y = name +'_y'
        z = name +'_z'
        return [x,y,z]

    def generate_four_IMU(name):
        x = name +'_x'
        y = name +'_y'
        z = name +'_z'
        w = name +'_w'
        return [x,y,z,w]

    def generate_cols_IMU(name):
        # temp
        temp = name+'_temperature'
        output = [temp]
        # acceleration 16
        acceleration16 = name+'_3D_acceleration_16'
        acceleration16 = generate_three_IMU(acceleration16)
        output.extend(acceleration16)
        # acceleration 6
        acceleration6 = name+'_3D_acceleration_6'
        acceleration6 = generate_three_IMU(acceleration6)
        output.extend(acceleration6)
        # gyroscope
        gyroscope = name+'_3D_gyroscope'
        gyroscope = generate_three_IMU(gyroscope)
        output.extend(gyroscope)
        # magnometer
        magnometer = name+'_3D_magnetometer'
        magnometer = generate_three_IMU(magnometer)
        output.extend(magnometer)
        # oreintation
        oreintation = name+'_4D_orientation'
        oreintation = generate_four_IMU(oreintation)
        output.extend(oreintation)
        return output

    def load_IMU():
        output = ['time_stamp','activity_id', 'heart_rate']
        hand = 'hand'
        hand = generate_cols_IMU(hand)
        output.extend(hand)
        chest = 'chest'
        chest = generate_cols_IMU(chest)
        output.extend(chest)
        ankle = 'ankle'
        ankle = generate_cols_IMU(ankle)
        output.extend(ankle)
        return output
    
    if included_class is not None:
        activities = included_class 
    else:
        activities = [1,2,3,4,5,6,7,9,10,11,12,13,16,17,18,19,20,24]
    
    # convention from pamap2
    activities_name = {
        0: 'transient',
        1: 'lying',
        2: 'sitting',
        3: 'standing',
        4: 'walking',
        5: 'running',
        6: 'cycling',
        7: 'Nordic_walking',
        9: 'watching_TV',
        10: 'computer_work',
        11: 'car driving',
        12: 'ascending_stairs',
        13: 'descending_stairs',
        16: 'vacuum_cleaning',
        17: 'ironing',
        18: 'folding_laundry',
        19: 'house_cleaning',
        20: 'playing_soccer',
        24: 'rope_jumping'
    }
        
    output = pd.DataFrame()
    cols = load_IMU()
    
    # subjects_dataset
    subject_features = []
    subject_label = []
        
    for i in range(101,110):
        path = dir + '/subject'+str(i) +'.dat'
        subject = pd.read_table(path, header=None, sep='\s+')
        subject.columns = cols 
        subject['id'] = i
        output = output.append(subject, ignore_index=True)
    
    output.reset_index(drop=True, inplace=True)
    
    # sort by timestamp and subject
    output = output.sort_values(by=['id','time_stamp'])
    
    # FIll Nan
    for colName in output.columns:
        output[colName] = output[colName].fillna(output[colName].mean())
    
    # include activites listed in activities
    output = output[output['activity_id'].isin(activities)]
    selected_activities_name = [activities_name[act] for act in activities]
    reindexing = {act: i for i, act in enumerate(activities)}
    # apply reindexing to pandas
    output['activity_id'] = output['activity_id'].apply(lambda x: reindexing[x])
    
    # delete timestamp, heart_rate, temperature, and orientation
    output.drop(columns=['time_stamp','heart_rate'], inplace=True)
    output.drop(columns=['hand_temperature','chest_temperature','ankle_temperature'], inplace=True)
    output.drop(columns=['hand_3D_acceleration_16_x', 'hand_3D_acceleration_16_y', 'hand_3D_acceleration_16_z',
                         'chest_3D_acceleration_16_x', 'chest_3D_acceleration_16_y', 'chest_3D_acceleration_16_z',
                         'ankle_3D_acceleration_16_x', 'ankle_3D_acceleration_16_y', 'ankle_3D_acceleration_16_z'], inplace=True)
    # drop magnetometer
    output.drop(columns=['hand_3D_magnetometer_x', 'hand_3D_magnetometer_y', 'hand_3D_magnetometer_z',
                         'chest_3D_magnetometer_x', 'chest_3D_magnetometer_y', 'chest_3D_magnetometer_z',
                         'ankle_3D_magnetometer_x', 'ankle_3D_magnetometer_y', 'ankle_3D_magnetometer_z'], inplace=True)
    output.drop(columns=['hand_4D_orientation_x','hand_4D_orientation_y','hand_4D_orientation_z','hand_4D_orientation_w',
                         'chest_4D_orientation_x','chest_4D_orientation_y','chest_4D_orientation_z','chest_4D_orientation_w',
                         'ankle_4D_orientation_x','ankle_4D_orientation_y','ankle_4D_orientation_z','ankle_4D_orientation_w'], inplace=True)
    
    # generate x and y for each unique subject
    subjects = output['id'].unique()
    
    window_length=int(seq_length*second)
    overlap = 1.0 - overlap_rate
    stride = int(window_length * overlap)
    
    for subject in subjects:
        subject_data = output[output['id'] == subject]
        subject_data.drop(columns=['id'], inplace=True)
        
        file_label = subject_data['activity_id']
        subject_data.drop(columns=['activity_id'], inplace=True)
        
        subject_data = subject_data.to_numpy()    
        
        features = []
        labels = []
        
        for i in range(0, subject_data.shape[0] - window_length + 1, stride):
            i1 = i
            i2 = i + window_length
            
            acc_gyro = subject_data[i1:i2].T
            # if there are NaN value , replace with mean of the window
            mean_without_nan = np.nanmean(acc_gyro, axis=1)
            # replace missing value in each row with mean
            acc_gyro = np.where(np.isnan(acc_gyro), mean_without_nan[:, np.newaxis], acc_gyro)
            
            x = acc_gyro
            
            if get_label == 'last':
                label = file_label.iloc[i2-1]
            elif get_label == 'avg':
                label = np.argmax(np.bincount(file_label[i1:i2]))
            
            features.append(x)
            labels.append(label)
        
        subject_features.append(np.array(features))
        subject_label.append(np.array(labels))
        print(f"data shape: {np.array(features).shape, np.array(labels).shape}")
        
    return subject_features, subject_label, selected_activities_name

def partition_data(feature_data, feature_label, test_size):
    
    subjects_train_feature, subjects_test_feature = [], []
    subjects_train_label, subjects_test_label = [], []
    for index, subject_data in enumerate(feature_data):
        try:
            X_train, X_test, y_train, y_test= train_test_split(subject_data, feature_label[index],test_size=test_size, stratify=feature_label[index])
        except ValueError:
            X_train, X_test, y_train, y_test= train_test_split(subject_data, feature_label[index],test_size=test_size)

        subjects_train_feature.append(X_train)
        subjects_train_label.append(y_train)
        subjects_test_feature.append(X_test)
        subjects_test_label.append(y_test)
    
        print("Test data shape: ", X_test.shape, y_test.shape)
        print("Train data shape:", X_train.shape, y_train.shape)
    
        
    # return train data, test data, auxilary data, and unlabeled data
    return subjects_train_feature, subjects_train_label, subjects_test_feature, subjects_test_label