from flask import Flask, request, send_file, jsonify
from flask_cors import CORS
import os
from huggingface_hub import InferenceClient
from moviepy.editor import ImageClip, AudioFileClip

app = Flask(__name__)
CORS(app)

HF_TOKEN = os.environ.get("HF_TOKEN")

client = InferenceClient(
    provider="fal-ai",
    api_key=HF_TOKEN,
)


@app.route('/generate-image', methods=['POST'])
def generate_image():
    data = request.get_json(silent=True) or {}
    prompt = data.get("prompt", "A beautiful sunset in Maharashtra")

    try:
        image = client.text_to_image(
            prompt,
            model="black-forest-labs/FLUX.1-schnell",
        )
    except Exception as e:
        return jsonify({"error": "AI इमेज तयार करण्यात अडचण आली", "details": str(e)}), 500

    image_path = "generated_image.png"
    image.save(image_path)
    return send_file(image_path, mimetype='image/png')


@app.route('/create-video', methods=['POST'])
def create_video():
    if 'image' not in request.files:
        return jsonify({"error": "कृपया फोटो अपलोड करा"}), 400

    image_file = request.files['image']
    image_path = "input_img.png"
    image_file.save(image_path)

    output_video = "output_video.mp4"

    clip = ImageClip(image_path).set_duration(5)

    if 'audio' in request.files:
        audio_file = request.files['audio']
        audio_path = "input_audio.mp3"
        audio_file.save(audio_path)
        audio = AudioFileClip(audio_path).subclip(0, 5)
        clip = clip.set_audio(audio)

    clip.write_videofile(output_video, fps=24, codec="libx264")

    return send_file(output_video, mimetype='video/mp4')


if __name__ == '__main__':
    port = int(os.environ.get("PORT", 5000))
    app.run(host='0.0.0.0', port=port)