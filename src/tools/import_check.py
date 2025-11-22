import sys
sys.path.insert(0, r'c:\Users\mamid\Image-Forgery-Detection-CNN\src')

try:
    import cnn.train_cnn as tc
    import cnn.cnn as c
    import model_training as mt
    print('Imports OK')
except Exception as e:
    print('Import error:', e)
    raise
