from flask import Flask, request, jsonify, render_template, send_file
import os
import sys
import numpy as np
import tensorflow as tf
from PIL import Image
import threading
import time
import uuid
import logging
from werkzeug.utils import secure_filename

# Suppress TensorFlow warnings
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
tf.get_logger().setLevel('ERROR')

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['OUTPUT_FOLDER'] = 'outputs'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size

# Create directories if they don't exist
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs(app.config['OUTPUT_FOLDER'], exist_ok=True)
os.makedirs('logs', exist_ok=True)

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('logs/app.log'),
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)

# Global variables for the model
img_size = 256  # Reduced for faster processing
vgg = None
vgg_model_outputs = None

# Style layers configuration
STYLE_LAYERS = [
    ('block1_conv1', 0.2),
    ('block2_conv1', 0.2),
    ('block3_conv1', 0.2),
    ('block4_conv1', 0.2),
    ('block5_conv1', 0.2)
]

content_layer = [('block5_conv2', 1)]

# Store active transfers with thread safety
active_transfers = {}
transfer_lock = threading.Lock()

def initialize_model():
    global vgg, vgg_model_outputs
    
    try:
        logger.info("Initializing TensorFlow...")
        
        # Set memory growth for GPU if available
        gpus = tf.config.experimental.list_physical_devices('GPU')
        if gpus:
            try:
                for gpu in gpus:
                    tf.config.experimental.set_memory_growth(gpu, True)
                logger.info(f"Found {len(gpus)} GPU(s)")
            except RuntimeError as e:
                logger.warning(f"GPU setup warning: {e}")
        
        logger.info("Loading VGG19 model...")
        # Load VGG19 model with error handling
        vgg = tf.keras.applications.VGG19(
            include_top=False,
            input_shape=(img_size, img_size, 3),
            weights='imagenet'
        )
        vgg.trainable = False
        
        # Create model for extracting features
        vgg_model_outputs = get_layer_outputs(vgg, STYLE_LAYERS + content_layer)
        logger.info("Model initialized successfully!")
        return True
        
    except Exception as e:
        logger.error(f"Error initializing model: {e}")
        logger.error(f"Error type: {type(e).__name__}")
        return False

def get_layer_outputs(vgg, layer_names):
    try:
        outputs = [vgg.get_layer(layer[0]).output for layer in layer_names]
        model = tf.keras.Model([vgg.input], outputs)
        return model
    except Exception as e:
        logger.error(f"Error creating layer outputs model: {e}")
        raise

def gram_matrix(A):
    GA = tf.matmul(A, tf.transpose(A))
    return GA

def compute_content_cost(content_output, generated_output):
    try:
        a_C = content_output[-1]
        a_G = generated_output[-1]
        
        _, n_H, n_W, n_C = a_G.get_shape().as_list()
        
        a_C_unrolled = tf.reshape(a_C, shape=[-1, n_H * n_W, n_C])
        a_G_unrolled = tf.reshape(a_G, shape=[-1, n_H * n_W, n_C])
        
        J_content = tf.reduce_sum(tf.square(tf.subtract(a_C_unrolled, a_G_unrolled))) / (4 * n_H * n_W * n_C)
        
        return J_content
    except Exception as e:
        logger.error(f"Error computing content cost: {e}")
        raise

def compute_layer_style_cost(a_S, a_G):
    try:
        _, n_H, n_W, n_C = a_G.get_shape().as_list()
        
        a_S = tf.transpose(tf.reshape(a_S, shape=[-1, n_H * n_W, n_C]), perm=[0, 2, 1])[0]
        a_G = tf.transpose(tf.reshape(a_G, shape=[-1, n_H * n_W, n_C]), perm=[0, 2, 1])[0]
        
        GS = gram_matrix(a_S)
        GG = gram_matrix(a_G)
        
        J_style_layer = tf.reduce_sum(tf.square(tf.subtract(GS, GG))) / (4 * (n_C**2) * (n_H * n_W)**2)
        
        return J_style_layer
    except Exception as e:
        logger.error(f"Error computing layer style cost: {e}")
        raise

def compute_style_cost(style_image_output, generated_image_output):
    try:
        J_style = 0
        a_S = style_image_output[:-1]
        a_G = generated_image_output[:-1]
        
        for i, weight in zip(range(len(a_S)), STYLE_LAYERS):
            J_style_layer = compute_layer_style_cost(a_S[i], a_G[i])
            J_style += weight[1] * J_style_layer
        
        return J_style
    except Exception as e:
        logger.error(f"Error computing style cost: {e}")
        raise

def total_cost(J_content, J_style, alpha=10, beta=40):
    J = alpha * J_content + beta * J_style
    return J

def clip_0_1(image):
    return tf.clip_by_value(image, clip_value_min=0.0, clip_value_max=1.0)

def tensor_to_image(tensor):
    try:
        tensor = tensor * 255
        tensor = np.array(tensor, dtype=np.uint8)
        if np.ndim(tensor) > 3:
            assert tensor.shape[0] == 1
            tensor = tensor[0]
        return Image.fromarray(tensor)
    except Exception as e:
        logger.error(f"Error converting tensor to image: {e}")
        raise

def train_step(generated_image, a_S, a_C):
    with tf.GradientTape() as tape:
        tape.watch(generated_image)
        a_G = vgg_model_outputs(generated_image)
        J_style = compute_style_cost(a_S, a_G)
        J_content = compute_content_cost(a_C, a_G)
        J = total_cost(J_content, J_style, alpha=10, beta=40)
    
    grad = tape.gradient(J, generated_image)
    if grad is not None:
        # Manual gradient descent with proper tensor operations
        learning_rate = 0.02
        updated_image = generated_image - learning_rate * grad
        updated_image = clip_0_1(updated_image)
        generated_image.assign(updated_image)
    return J

def preprocess_image(image_path):
    try:
        image = Image.open(image_path).convert('RGB')
        image = image.resize((img_size, img_size), Image.Resampling.LANCZOS)
        image = np.array(image) / 255.0  # Normalize to [0,1]
        image = tf.constant(np.reshape(image, ((1,) + image.shape)))
        return tf.Variable(tf.cast(image, tf.float32))
    except Exception as e:
        logger.error(f"Error preprocessing image {image_path}: {e}")
        raise

def update_transfer_status(transfer_id, **kwargs):
    with transfer_lock:
        if transfer_id in active_transfers:
            active_transfers[transfer_id].update(kwargs)

def style_transfer_process(transfer_id, content_path, style_path):
    try:
        logger.info(f"Starting style transfer for {transfer_id}")
        
        # Update status
        update_transfer_status(transfer_id, status='processing', progress=0)
        
        # Check if model is initialized
        if vgg is None or vgg_model_outputs is None:
            raise Exception("Model not initialized")
        
        # Preprocess images
        logger.info("Preprocessing images...")
        content_image = preprocess_image(content_path)
        style_image = preprocess_image(style_path)
        
        # Get feature representations
        logger.info("Extracting features...")
        a_C = vgg_model_outputs(content_image)
        a_S = vgg_model_outputs(style_image)
        
        # Initialize generated image with proper Variable creation
        generated_image = tf.Variable(
            tf.cast(content_image, tf.float32),
            trainable=True,
            name='generated_image'
        )
        
        # Add some noise to the initial image
        noise = tf.random.uniform(tf.shape(generated_image), -0.25, 0.25)
        initial_image = tf.add(generated_image, noise)
        initial_image = tf.clip_by_value(initial_image, clip_value_min=0.0, clip_value_max=1.0)
        generated_image.assign(initial_image)
        
        # Training loop - Reduced to 2000 epochs for faster processing
        epochs = 20
        logger.info(f"Starting training for {epochs} epochs...")
        
        for i in range(epochs):
            # Check if transfer was cancelled
            with transfer_lock:
                if transfer_id not in active_transfers:
                    logger.info(f"Transfer {transfer_id} was cancelled")
                    return
            
            # Training step
            try:
                loss = train_step(generated_image, a_S, a_C)
            except Exception as e:
                logger.error(f"Error in training step {i}: {e}")
                raise
            
            # Update progress every 20 steps
            if i % 20 == 0:
                progress = int((i / epochs) * 100)
                update_transfer_status(transfer_id, progress=progress)
                
                if i % 200 == 0:
                    logger.info(f"Epoch {i}/{epochs} - Progress: {progress}% - Loss: {loss.numpy():.4f}")
                
                # Save intermediate result every 400 steps
                if i % 400 == 0 and i > 0:
                    try:
                        result_image = tensor_to_image(generated_image)
                        output_path = os.path.join(app.config['OUTPUT_FOLDER'], f'{transfer_id}.jpg')
                        result_image.save(output_path, quality=95)
                    except Exception as e:
                        logger.warning(f"Could not save intermediate result: {e}")
        
        # Final result
        logger.info("Saving final result...")
        result_image = tensor_to_image(generated_image)
        output_path = os.path.join(app.config['OUTPUT_FOLDER'], f'{transfer_id}.jpg')
        result_image.save(output_path, quality=95)
        
        update_transfer_status(transfer_id, status='completed', progress=100, output_path=output_path)
        logger.info(f"Style transfer completed for {transfer_id}")
        
    except Exception as e:
        logger.error(f"Error in style transfer process for {transfer_id}: {e}")
        update_transfer_status(transfer_id, status='error', error=str(e))

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/upload', methods=['POST'])
def upload_files():
    try:
        if 'content_image' not in request.files or 'style_image' not in request.files:
            return jsonify({'error': 'Both content and style images are required'}), 400
        
        content_file = request.files['content_image']
        style_file = request.files['style_image']
        
        if content_file.filename == '' or style_file.filename == '':
            return jsonify({'error': 'No files selected'}), 400
        
        # Validate file types
        allowed_extensions = {'png', 'jpg', 'jpeg', 'gif', 'bmp'}
        def allowed_file(filename):
            return '.' in filename and filename.rsplit('.', 1)[1].lower() in allowed_extensions
        
        if not allowed_file(content_file.filename) or not allowed_file(style_file.filename):
            return jsonify({'error': 'Invalid file type. Please use PNG, JPG, JPEG, GIF, or BMP'}), 400
        
        # Generate unique transfer ID
        transfer_id = str(uuid.uuid4())
        
        # Save uploaded files with secure filenames
        content_filename = secure_filename(f'{transfer_id}_content.jpg')
        style_filename = secure_filename(f'{transfer_id}_style.jpg')
        
        content_path = os.path.join(app.config['UPLOAD_FOLDER'], content_filename)
        style_path = os.path.join(app.config['UPLOAD_FOLDER'], style_filename)
        
        content_file.save(content_path)
        style_file.save(style_path)
        
        # Initialize transfer tracking
        with transfer_lock:
            active_transfers[transfer_id] = {
                'status': 'queued',
                'progress': 0,
                'content_path': content_path,
                'style_path': style_path,
                'created_at': time.time()
            }
        
        logger.info(f"Created transfer {transfer_id}")
        
        # Start style transfer in background
        thread = threading.Thread(
            target=style_transfer_process,
            args=(transfer_id, content_path, style_path)
        )
        thread.daemon = True
        thread.start()
        
        return jsonify({'transfer_id': transfer_id})
        
    except Exception as e:
        logger.error(f"Error in upload_files: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/status/<transfer_id>')
def get_status(transfer_id):
    try:
        with transfer_lock:
            if transfer_id not in active_transfers:
                return jsonify({'error': 'Transfer not found'}), 404
            
            # Return a copy to avoid threading issues
            status = dict(active_transfers[transfer_id])
            # Remove file paths from response for security
            status.pop('content_path', None)
            status.pop('style_path', None)
            status.pop('output_path', None)
            
            return jsonify(status)
    except Exception as e:
        logger.error(f"Error getting status for {transfer_id}: {e}")
        return jsonify({'error': 'Internal server error'}), 500

@app.route('/result/<transfer_id>')
def get_result(transfer_id):
    try:
        with transfer_lock:
            if transfer_id not in active_transfers:
                return jsonify({'error': 'Transfer not found'}), 404
            
            transfer = active_transfers[transfer_id]
            if transfer['status'] != 'completed':
                return jsonify({'error': 'Transfer not completed'}), 400
            
            if 'output_path' not in transfer or not os.path.exists(transfer['output_path']):
                return jsonify({'error': 'Result file not found'}), 404
        
        return send_file(transfer['output_path'], mimetype='image/jpeg')
        
    except Exception as e:
        logger.error(f"Error serving result for {transfer_id}: {e}")
        return jsonify({'error': 'Internal server error'}), 500

@app.route('/cancel/<transfer_id>', methods=['POST'])
def cancel_transfer(transfer_id):
    with transfer_lock:
        if transfer_id in active_transfers:
            del active_transfers[transfer_id]
            return jsonify({'message': 'Transfer cancelled'})
        else:
            return jsonify({'error': 'Transfer not found'}), 404

# Cleanup old transfers periodically
def cleanup_old_transfers():
    while True:
        try:
            current_time = time.time()
            with transfer_lock:
                # Remove transfers older than 2 hours
                to_remove = []
                for transfer_id, transfer in active_transfers.items():
                    if current_time - transfer.get('created_at', 0) > 7200:  # 2 hours
                        to_remove.append(transfer_id)
                
                for transfer_id in to_remove:
                    # Clean up files
                    transfer = active_transfers[transfer_id]
                    for path_key in ['content_path', 'style_path', 'output_path']:
                        if path_key in transfer and os.path.exists(transfer[path_key]):
                            try:
                                os.remove(transfer[path_key])
                            except Exception as e:
                                logger.error(f"Error removing file: {e}")
                    
                    del active_transfers[transfer_id]
                    logger.info(f"Cleaned up old transfer {transfer_id}")
            
            time.sleep(600)  # Check every 10 minutes
            
        except Exception as e:
            logger.error(f"Error in cleanup thread: {e}")
            time.sleep(600)

if __name__ == '__main__':
    print("Initializing neural style transfer model...")
    try:
        if initialize_model():
            print("Model initialized successfully!")
            
            # Start cleanup thread
            cleanup_thread = threading.Thread(target=cleanup_old_transfers)
            cleanup_thread.daemon = True
            cleanup_thread.start()
            
            print("Starting server on http://localhost:5000")
            app.run(debug=False, host='0.0.0.0', port=5000, threaded=True)
        else:
            print("Failed to initialize model. Please check your TensorFlow installation.")
            
    except Exception as e:
        print(f"Failed to start application: {e}")
        logger.error(f"Startup error: {e}")