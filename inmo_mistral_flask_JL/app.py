from utilities_inmo import LLM_response
from flask import Flask, render_template, request
import markdown

app = Flask(__name__)

@app.route('/')
def home():
    return render_template('home.html', val='')

@app.route('/generar_anuncio', methods=['POST'])
def generate_ad():
    if request.method == 'POST':
        caracteristicas = request.form.get('CARACTERISTICAS', '').strip()
        
        # Comprobamos que tenemos los datos necesarios
        if not caracteristicas or caracteristicas == '':
            return render_template('home.html', 
                val='Por favor, introduce las caracteristicas del inmueble.')
        
        # Solicitamos la generación de anunció a Mistral AI
        try:
            anuncio_generado = LLM_response(caracteristicas)
            
            # Temporalmente mostramos por consola el anuncio
            print("=" * 50)
            print("ANUNCIO GENERADO:")
            print(anuncio_generado)
            print("=" * 50)
            
            # Convertir markdown a HTML
            anuncio_html = markdown.markdown(
                anuncio_generado,
                extensions=['extra', 'nl2br', 'sane_lists']
            )
            
            # Mostrar html con el resultado
            return render_template('home.html',
                caracteristicas_input=caracteristicas,
                val=anuncio_html)
                
        except Exception as e:
            return render_template('home.html',
                val=f'Error al generar el anuncio: {str(e)}. Por favor, inténtalo de nuevo.')

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)