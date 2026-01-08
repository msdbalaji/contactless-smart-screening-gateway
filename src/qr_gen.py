import pyqrcode, os
from .config import SCREENSHOT_DIR
def generate(empid='EMP001', name='Test User', vacc_status='Fully Vaccinated', last_date='2021-09-25', location='Nobel Hospital', outfile=None):
    payload = f"""EmployeeID: {empid}
Name: {name}
Vaccination Status: {vacc_status}
Last Vaccine Date: {last_date}
Location: {location}
"""
    if outfile is None: outfile = os.path.join(SCREENSHOT_DIR, f'qr_{empid}.png')
    qr = pyqrcode.create(payload, error='H'); qr.png(outfile, scale=6)
    print('Saved:', outfile); return outfile
if __name__=='__main__': generate()
