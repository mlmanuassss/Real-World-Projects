import gradio as gr
from pets_model import predict

def classify(image):
    # gradio passes a picture; the label widget wants {breed: probability}
    image.save("upload.jpg")
    return dict(predict("upload.jpg", k=5))

gr.Interface(classify, gr.Image(type="pil"), gr.Label(num_top_classes=5),
             title="Which breed is it?").launch()
