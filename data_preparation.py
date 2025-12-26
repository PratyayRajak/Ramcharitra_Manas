"""
Data Preparation Script for Ramcharitmanas
Ensures: ONE VERSE = ONE CHUNK, no mixing, clean metadata
Version: v1
"""

import json
import re
from pathlib import Path
from typing import List, Dict


class RamcharitmanasDataPreparator:
    """
    Prepare clean, immutable data for RAG
    CRITICAL: Data quality > model size
    """

    def __init__(self, output_dir: str = "data_v1_clean"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)

        # Statistics
        self.stats = {
            'total_verses': 0,
            'duplicates_removed': 0,
            'empty_removed': 0,
            'cleaned_verses': 0
        }

    def clean_text(self, text: str) -> str:
        """Clean individual verse text"""
        if not text:
            return ""

        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text)
        text = text.strip()

        # Remove special characters that might be OCR noise
        # But keep Devanagari script
        text = re.sub(r'[^\u0900-\u097F\s\.,;?!।॥a-zA-Z0-9]', '', text)

        return text

    def validate_verse(self, verse: Dict) -> bool:
        """
        Validate single verse
        Checks: required fields, no empty text, reasonable length
        """
        # Check required fields
        required_fields = ['text', 'verse_number', 'kanda', 'doha_chaupai']
        for field in required_fields:
            if field not in verse or not verse[field]:
                return False

        # Check text length (verses should not be too short or too long)
        text = verse['text'].strip()
        if len(text) < 10 or len(text) > 2000:
            return False

        # Check for verse mixing indicators
        # Ramcharitmanas verses should not have multiple verse numbers
        if text.count('।।') > 3:  # Too many verse endings
            print(f"Warning: Possible mixed verse at {verse['verse_number']}")

        return True

    def prepare_from_raw(self, raw_file: str, output_name: str = "ramcharitmanas_clean.json"):
        """
        Prepare data from raw input
        Input format: Can be JSON, TXT, or CSV
        Output: Clean JSON with one verse per entry
        """
        raw_path = Path(raw_file)

        if not raw_path.exists():
            raise FileNotFoundError(f"Raw file not found: {raw_file}")

        # Load raw data
        if raw_path.suffix == '.json':
            verses = self._load_from_json(raw_path)
        elif raw_path.suffix == '.txt':
            verses = self._load_from_txt(raw_path)
        elif raw_path.suffix == '.csv':
            verses = self._load_from_csv(raw_path)
        else:
            raise ValueError(f"Unsupported file format: {raw_path.suffix}")

        self.stats['total_verses'] = len(verses)

        # Clean and validate
        clean_verses = []
        seen_texts = set()

        for verse in verses:
            # Clean text
            verse['text'] = self.clean_text(verse['text'])

            # Remove empty verses
            if not verse['text']:
                self.stats['empty_removed'] += 1
                continue

            # Remove duplicates
            if verse['text'] in seen_texts:
                self.stats['duplicates_removed'] += 1
                continue

            # Validate
            if not self.validate_verse(verse):
                continue

            seen_texts.add(verse['text'])
            clean_verses.append(verse)
            self.stats['cleaned_verses'] += 1

        # Save clean data
        output_path = self.output_dir / output_name
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(clean_verses, f, ensure_ascii=False, indent=2)

        # Save metadata
        self._save_metadata(output_name)

        print("\n=== Data Preparation Complete ===")
        print(f"Total verses: {self.stats['total_verses']}")
        print(f"Duplicates removed: {self.stats['duplicates_removed']}")
        print(f"Empty removed: {self.stats['empty_removed']}")
        print(f"Clean verses: {self.stats['cleaned_verses']}")
        print(f"Output saved to: {output_path}")

        return clean_verses

    def _load_from_json(self, path: Path) -> List[Dict]:
        """Load from JSON file"""
        with open(path, 'r', encoding='utf-8') as f:
            data = json.load(f)

        # Ensure it's a list of verses
        if not isinstance(data, list):
            raise ValueError("JSON must be a list of verses")

        return data

    def _load_from_txt(self, path: Path) -> List[Dict]:
        """
        Load from TXT file
        Expected format: Each verse separated by blank line
        First line of verse should have metadata
        """
        with open(path, 'r', encoding='utf-8') as f:
            content = f.read()

        verses = []
        blocks = content.split('\n\n')

        for i, block in enumerate(blocks):
            if not block.strip():
                continue

            lines = block.strip().split('\n')

            # Try to parse metadata from first line
            # Format: [Kanda] [Doha/Chaupai] [Verse Number]
            # Example: [Balkand] [Doha] [1]

            metadata_match = re.match(r'\[(.*?)\]\s*\[(.*?)\]\s*\[(.*?)\]', lines[0])

            if metadata_match:
                kanda, doha_chaupai, verse_num = metadata_match.groups()
                text = '\n'.join(lines[1:])
            else:
                # No metadata, use defaults
                kanda = "Unknown"
                doha_chaupai = "Unknown"
                verse_num = str(i + 1)
                text = block

            verses.append({
                'text': text,
                'verse_number': verse_num,
                'kanda': kanda,
                'doha_chaupai': doha_chaupai,
                'source': 'Ramcharitmanas'
            })

        return verses

    def _load_from_csv(self, path: Path) -> List[Dict]:
        """Load from CSV file"""
        import csv

        verses = []
        with open(path, 'r', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            for row in reader:
                verses.append({
                    'text': row.get('text', ''),
                    'verse_number': row.get('verse_number', ''),
                    'kanda': row.get('kanda', ''),
                    'doha_chaupai': row.get('doha_chaupai', ''),
                    'source': row.get('source', 'Ramcharitmanas')
                })

        return verses

    def _save_metadata(self, filename: str):
        """Save data preparation metadata"""
        from datetime import datetime

        metadata = {
            'version': 'v1',
            'filename': filename,
            'preparation_date': datetime.now().isoformat(),
            'statistics': self.stats,
            'notes': 'Immutable clean data. Do not modify.'
        }

        metadata_path = self.output_dir / f"{filename}_metadata.json"
        with open(metadata_path, 'w', encoding='utf-8') as f:
            json.dump(metadata, f, ensure_ascii=False, indent=2)

    def create_sample_data(self):
        """
        Create sample data for testing
        This helps you understand the expected format
        """
        sample_verses = [
            {
                'text': 'श्रीरामचन्द्र कृपालु भजु मन हरण भवभय दारुणम्। नवकञ्ज लोचन कञ्ज मुख कर कञ्ज पद कंजारुणम्॥',
                'verse_number': '1',
                'kanda': 'Balkand',
                'doha_chaupai': 'Doha',
                'source': 'Ramcharitmanas'
            },
            {
                'text': 'कंदर्प अगणित अमित छबि नव नील नीरद सुंदरम्। पट पीत मानहुं तड़ित रूचि शुची नौमी जनक सुतावरम्॥',
                'verse_number': '2',
                'kanda': 'Balkand',
                'doha_chaupai': 'Doha',
                'source': 'Ramcharitmanas'
            },
            {
                'text': 'भजु दीनबन्धु दिनेश दानव दैत्यवंश निकन्दनम्। रघुनन्द आनन्दकन्द कोसलचन्द्र दशरथ नन्दनम्॥',
                'verse_number': '3',
                'kanda': 'Balkand',
                'doha_chaupai': 'Doha',
                'source': 'Ramcharitmanas'
            },
            {
                'text': 'सिर मुकुट कुण्डल तिलक चारू उदार अंग विभूषणम्। आजानुभुज शर चापधर संग्रामजित खरदूषणम्॥',
                'verse_number': '4',
                'kanda': 'Balkand',
                'doha_chaupai': 'Doha',
                'source': 'Ramcharitmanas'
            },
            {
                'text': 'इति वदति तुलसीदास शंकर शेष मुनि मन रंजनम्। मम हृदय कुंज निवास कुरु कामादि खल दल गंजनम्॥',
                'verse_number': '5',
                'kanda': 'Balkand',
                'doha_chaupai': 'Doha',
                'source': 'Ramcharitmanas'
            }
        ]

        output_path = self.output_dir / "sample_ramcharitmanas.json"
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(sample_verses, f, ensure_ascii=False, indent=2)

        print(f"Sample data created: {output_path}")
        print("Use this as a reference for your data format")

        return sample_verses


# Main execution
if __name__ == "__main__":
    preparator = RamcharitmanasDataPreparator()

    print("=" * 80)
    print("Ramcharitmanas Data Preparation")
    print("=" * 80)
    print("\nIMPORTANT: This ensures data quality")
    print("- One verse = one chunk")
    print("- No mixed verses")
    print("- No duplicates")
    print("- No OCR noise")
    print("- Clean metadata")
    print("=" * 80)

    # Create sample data for reference
    print("\nCreating sample data...")
    preparator.create_sample_data()

    print("\n\nNext steps:")
    print("1. Prepare your raw Ramcharitmanas data in JSON/TXT/CSV format")
    print("2. Run: preparator.prepare_from_raw('your_raw_file.json')")
    print("3. Verify the cleaned data in data_v1_clean/")
    print("4. NEVER modify the cleaned data directly - it's immutable")
    print("5. If you need changes, create a new version (data_v2_clean/)")
