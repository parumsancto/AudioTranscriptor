# From video
# https://www.youtube.com/watch?v=Cd3pcIZTHN4
from pathlib import Path
import whisper

def main():
	model_name = 'medium'
	print(f'Loading model {model_name} ...')

	model = whisper.load_model(
		name=model_name,
		download_root='./model/'
	)
	print('Model loaded')

	audio_path = './audio_src/06 - Burning.mp3'
	language = 'uk'

	result = model.transcribe(
		audio_path,
		language=language,
		verbose=True,
		word_timestamps=True,
		fp16=False,
	)

	print(result['text'])


if __name__ == "__main__":
	main()
