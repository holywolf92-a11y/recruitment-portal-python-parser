"""A CV that only mentions a CNIC, passport or licence number must stay a CV; real ID papers must stay ID papers.

Run: python -m unittest tests.test_cv_not_id_paper
"""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from split_and_categorize import _classify_text_document  # noqa: E402


def category(text: str) -> str:
    return _classify_text_document(text)[0]


CV_BODY = """
OBJECTIVE
To work in a respected company where I can use my abilities and grow with the team.
WORK EXPERIENCE
Helper, ABC Textile Mills, Faisalabad, 2018 to 2021
Machine operator, XYZ Foods, Lahore, 2021 to 2024
EDUCATION
Matric, Faisalabad Board, 2016
SKILLS
Packing, loading, machine cleaning, team work
LANGUAGES
Urdu, English, Punjabi
"""


class CvPagesStayCvs(unittest.TestCase):
    def test_cv_with_a_cnic_number(self):
        self.assertEqual(category("ALI RAZA\nPERSONAL INFORMATION\nFather Name: Akram\nCNIC: 33100-1234567-1\n"
                                  "Date of Birth: 01-01-2000\nGender: Male\nNationality: Pakistani\n" + CV_BODY), "cv_resume")

    def test_cv_with_passport_details(self):
        self.assertEqual(category("ALI RAZA\nPassport No: AB1234567\nDate of Issue: 01-01-2022\nDate of Expiry: 01-01-2032\n"
                                  "Place of Issue: Faisalabad\nNationality: Pakistani\n" + CV_BODY), "cv_resume")

    def test_europass_first_page(self):
        self.assertEqual(category("""Ali Raza
            Passport: AB1234567 ID: 33100-1234567-1 Date of birth: 01/01/2000 Place of birth: Faisalabad, Pakistan
            Nationality: Pakistani Gender: Male Phone number: (+92) 3001234567 (Mobile) Email address: someone@example.com
            Address: Street 1, 38000, Faisalabad, Pakistan (Home)
            ABOUT ME  Hardworking person looking for a job in a warehouse in Europe.
            WORK EXPERIENCE  2018 to 2021 Faisalabad, Pakistan. Helper, ABC Textile Mills"""), "cv_resume")

    def test_driver_cv_that_mentions_a_licence(self):
        self.assertEqual(category("ALI RAZA\nHeavy vehicle driver\nDriving License: HTV\nLicense No: 12345\n"
                                  "Vehicle types: trailer, dumper\n" + CV_BODY), "cv_resume")

    def test_cv_page_with_a_long_capital_line(self):
        self.assertEqual(category("ALIRAZAHEAVYVEHICLEDRIVER2024\nPassport: AB1234567\nNationality: Pakistani\n" + CV_BODY), "cv_resume")


class EuropassHeader(unittest.TestCase):
    def test_header_page_with_few_headings(self):
        self.assertEqual(category("""Ali Raza Passport: AB1234567 ID: 3310012345671 Work permit: Pakistani
            Date of birth: 01/01/2000 Place of birth: Faisalabad, Pakistan Nationality: Pakistani Sex: Male
            Phone: (+92) 3001234567 (Mobile) Email: someone@example.com Whatsapp Messenger: 03001234567
            Address: Street 1, 38000, Faisalabad, Pakistan (Home)
            QUALITY MANAGER - ABC INDUSTRIES, MULTAN - 01/01/2020 - CURRENT"""), "cv_resume")


class RealPapersStayWhatTheyAre(unittest.TestCase):
    def test_passport_main_page(self):
        self.assertEqual(category("""ISLAMIC REPUBLIC OF PAKISTAN PASSPORT
            Type P Country Code PAK Passport Number AB1234567
            Surname RAZA Given Names ALI Nationality PAKISTANI Date of Birth 01 JAN 2000
            Citizenship Number 33100-1234567-1 Sex M Place of Birth FAISALABAD, PAK Father Name AKRAM
            Date of Issue 01 JAN 2022 Date of Expiry 01 JAN 2032 Issuing Authority PAKISTAN Tracking Number 12345678901
            P<PAKRAZA<<ALI<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<
            AB1234567<4PAK0001011M32010113310012345671<<46"""), "passport")

    def test_cnic_front(self):
        self.assertEqual(category("""PAKISTAN National Identity Card ISLAMIC REPUBLIC OF PAKISTAN
            Name Ali Raza Father Name Akram Gender M Country of Stay Pakistan Identity Number 33100-1234567-1
            Date of Birth 01.01.2000 Date of Issue 01.01.2020 Date of Expiry 01.01.2030 Holder's Signature"""), "cnic")

    def test_cnic_back(self):
        self.assertEqual(category("33100-1234567-1 Registrar General of Pakistan"), "cnic")

    def test_driving_license(self):
        self.assertEqual(category("""DRIVING LICENSE TRAFFIC POLICE PUNJAB License No. FS-20-1234
            Name ALI RAZA S/o AKRAM Address CHAK 1 JB Date of Birth 01-Jan-00 Blood Group B+
            Vehicle LTV Licensing Authority Issue Date 01-Jan-22 Validity 01-Jan-27"""), "driving_license")

    def test_police_certificate(self):
        self.assertEqual(category("""POLICE CHARACTER CERTIFICATE District Police Officer Faisalabad
            This is to certify that Mr Ali Raza S/O Akram CNIC 33100-1234567-1 Passport AB1234567 has no criminal record.
            This certificate is issued for immigration purpose. Verification by e-mail: office@example.com"""),
            "police_character_certificate")

    def test_license_card_that_shows_the_cnic_number(self):
        self.assertEqual(category("""DRIVING LICENSE. TRAFFIC POLICE, PUNJAB. License No. FS-20-1234 Name : ALI RAZA
            S/o W/o D/o: AKRAM Address : CHAK 1 JB CNIC No. : 3310012345671 Date of Birth: 01-Jan-00 Blood Group: B+
            Licensing Authority Issue Date : 01-Jan-22 Expiry Date : 01-Jan-27"""), "driving_license")

    def test_medical_report_is_not_a_passport(self):
        self.assertNotIn(category("""Wafid GCC Slip No. 123456789 Detailed candidate report Medical center name ABC Centre
            Date examined 01/01/2026 CANDIDATE INFORMATION First name ALI Passport No AB1234567 Nationality Pakistani
            Passport issue place Pakistan Date of issue 01/01/2022 National ID 3310012345671"""), {"passport", "cnic"})

    def test_work_letter_is_not_a_cnic(self):
        self.assertEqual(category("""ABC Hotel. Experience Certificate. To whom it may concern. This is to certify that
            Mr Ali Raza S/O Akram, CNIC No. 33100-1234567-1, worked with us from January 2020 to May 2022 as a cook."""),
            "experience_certificates")


if __name__ == "__main__":
    unittest.main()
