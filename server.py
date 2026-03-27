from flask import Flask, request,jsonify
from net import SimpleCNN
from flask_cors import CORS
import torch
import torchvision.transforms as transforms
from PIL import Image
import io


app = Flask(__name__)
CORS(app)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = SimpleCNN(num_classes=2)
model.load_state_dict(torch.load("model.pth",map_location=device))
model.to(device)
model.eval()

transforms = transforms.Compose([
    transforms.Resize((128,128)),
    transforms.ToTensor(),
    transforms.Normalize([0.5],[0.5])
])

class_labels  = ['Normalize','Pneumonia']
@app.route('/predict',methods=['POST'])
def predict():
    if'file'not in request.files:
        return "No file uploaded",400

    file = request.files['file']
    if file.filename == "":
        return "Empty file name",400


    try:
        image_bytes = file.read()
        image = Image.open(io.BytesIO(image_bytes)).convert('RGB')
        image = transforms(image).unsqueeze(0).to(device)

        with torch.no_grad():
            output = model(image)
            _,predicted = torch.max(output,1)
            label = class_labels[predicted.item()]

            return jsonify(label)
    except Exception as e:
        return jsonify({'error':str(e)}),500


if __name__ == "__main__":
    app.run(debug=True)