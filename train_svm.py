import os
import argparse
from glob import glob
import cv2
import numpy as np
from skimage.feature import hog
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from sklearn import metrics
import joblib


def get_image_paths(split_dir, classes=('cats', 'dogs'), max_per_class=None):
    paths = []
    labels = []
    for idx, cls in enumerate(classes):
        cls_dir = os.path.join(split_dir, cls)
        if not os.path.isdir(cls_dir):
            continue
        files = glob(os.path.join(cls_dir, '*'))
        if max_per_class:
            files = files[:max_per_class]
        paths.extend(files)
        labels.extend([idx] * len(files))
    return paths, labels


def read_and_preprocess(path, img_size=(128, 128)):
    img = cv2.imread(path)
    if img is None:
        return None
    img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    img = cv2.resize(img, img_size)
    return img


def extract_hog_features(images, pixels_per_cell=(8, 8)):
    from skimage.feature import hog
    feats = []
    for im in images:
        f = hog(im, pixels_per_cell=pixels_per_cell, cells_per_block=(2, 2), feature_vector=True)
        feats.append(f)
    return np.array(feats)


def load_split(root, split, max_per_class=None):
    split_dir = os.path.join(root, split)
    paths, labels = get_image_paths(split_dir, max_per_class=max_per_class)
    images = []
    good_labels = []
    for p, l in zip(paths, labels):
        im = read_and_preprocess(p)
        if im is None:
            continue
        images.append(im)
        good_labels.append(l)
    return np.array(images), np.array(good_labels)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-dir', type=str, default='archive (1)/dataset', help='Root folder with train/validation/test subfolders')
    parser.add_argument('--model-out', type=str, default='models/svm_hog.joblib', help='Output path for the trained model')
    parser.add_argument('--max-per-class', type=int, default=1000, help='Limit how many images per class to use (for quick tests)')
    parser.add_argument('--img-size', type=int, default=128, help='Resize images to square size (default 128)')
    args = parser.parse_args()

    root = args.data_dir
    if not os.path.isdir(root):
        raise SystemExit(f"Data folder not found: {root}")

    print('Loading data (this may take a while)...')
    X_train_img, y_train = load_split(root, 'train', max_per_class=args.max_per_class)
    X_val_img, y_val = load_split(root, 'validation', max_per_class=args.max_per_class)
    X_test_img, y_test = load_split(root, 'test', max_per_class=args.max_per_class)

    print(f'Train: {len(X_train_img)} images, Val: {len(X_val_img)}, Test: {len(X_test_img)}')

    if len(X_train_img) == 0:
        raise SystemExit('No training images found. Check the `--data-dir` path.')

    print('Extracting HOG features (train)...')
    X_train = extract_hog_features(X_train_img)
    print('Extracting HOG features (validation)...')
    X_val = extract_hog_features(X_val_img) if len(X_val_img) else np.empty((0, X_train.shape[1]))
    print('Extracting HOG features (test)...')
    X_test = extract_hog_features(X_test_img) if len(X_test_img) else np.empty((0, X_train.shape[1]))

    print('Training classifier...')
    clf = Pipeline([
        ('scaler', StandardScaler()),
        ('svc', LinearSVC(class_weight='balanced', max_iter=10000, random_state=42))
    ])
    clf.fit(X_train, y_train)

    os.makedirs(os.path.dirname(args.model_out), exist_ok=True)
    joblib.dump({'pipeline': clf}, args.model_out)
    print(f'Model saved to {args.model_out}')

    if len(X_val):
        y_pred_val = clf.predict(X_val)
        print('Validation results:')
        print(metrics.classification_report(y_val, y_pred_val, target_names=['cat', 'dog']))

    if len(X_test):
        y_pred_test = clf.predict(X_test)
        print('Test results:')
        print(metrics.classification_report(y_test, y_pred_test, target_names=['cat', 'dog']))


if __name__ == '__main__':
    main()
#!/usr/bin/env python3                                                          