from flask import Flask, send_from_directory, render_template, request

from fft_cnr import fft_cnr

from dice.core.noise import MIN_CNR_PEAK_FWHM, peak_fwhm_samples

app = Flask(__name__)


def narrow_peak_note(values):
    """A note for a peak too narrow for fft-cnr to estimate the CNR well, or None."""
    width = peak_fwhm_samples(values)
    if not width < MIN_CNR_PEAK_FWHM:  # a nan width (no peak) is not narrow
        return None
    return (
        f"The peak is {width:.1f} values wide at half maximum. For peaks narrower than about "
        f"{MIN_CNR_PEAK_FWHM:g} values, fft-cnr overestimates the noise, so this estimate is "
        "probably too low."
    )


@app.route('/robots.txt')
def robots_txt():
    return send_from_directory(app.static_folder, 'robots.txt')

@app.route('/sitemap.xml')
def sitemap_xml():
    return send_from_directory(app.static_folder, 'sitemap.xml')

@app.route('/', methods=['GET', 'POST'])
def home():
    if request.method == 'POST':
        values = request.form.get('values', '').strip()
        if values:
            try:
                # Try splitting by commas
                values_list = list(map(float, values.split(',')))
            except ValueError:
                try:
                    # If that fails, try splitting by spaces
                    values_list = list(map(float, values.split()))
                except ValueError:
                    return render_template('error.html', error_message='Please enter a valid list of comma-separated or space-separated numbers.')

            try:
                result = fft_cnr(values_list)
                return render_template('result.html', cnr=f"{result.cnr:.2f}",
                                       narrow_peak_note=narrow_peak_note(values_list))
            except Exception as e:
                return render_template('error.html', error_message=f'Error processing data: {str(e)}')
        else:
            return render_template('error.html', error_message='No data provided. Please enter a valid list of numbers.')
    return render_template('home.html')

if __name__ == '__main__':
    app.run(debug=False)