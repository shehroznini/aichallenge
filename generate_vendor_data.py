"""
Synthetic Vendor Approval Data Generator for Ride-Hailing Apps
Generates realistic vendor (driver) approval workflow data with delays and inefficiencies
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import random

# Set random seed for reproducibility
np.random.seed(42)
random.seed(42)

# Configuration
NUM_VENDORS = 1500
CITIES = ['Dubai', 'Abu Dhabi', 'Riyadh', 'Jeddah', 'Cairo', 'Amman', 'Doha', 'Kuwait City']
DOCUMENT_TYPES = ['drivers_license', 'vehicle_registration', 'insurance', 'background_check']
DOCUMENT_STATUS_OPTIONS = ['verified', 'pending', 'rejected', 'missing']

# Regional processing time multipliers (some cities are slower)
CITY_EFFICIENCY = {
    'Dubai': 1.0,
    'Abu Dhabi': 1.1,
    'Riyadh': 1.3,
    'Jeddah': 1.4,
    'Cairo': 1.6,
    'Amman': 1.2,
    'Doha': 0.9,
    'Kuwait City': 1.1
}

# Base processing times (in hours) for each document type
BASE_PROCESSING_TIMES = {
    'drivers_license': {'mean': 4, 'std': 2},
    'vehicle_registration': {'mean': 6, 'std': 3},
    'insurance': {'mean': 8, 'std': 4},
    'background_check': {'mean': 48, 'std': 12}  # Background checks take longest
}

def generate_vendor_applications():
    """Generate synthetic vendor application data"""
    
    vendors = []
    start_date = datetime(2025, 1, 1)
    
    for vendor_id in range(1, NUM_VENDORS + 1):
        # Random application submission time
        days_offset = random.randint(0, 365)
        hours_offset = random.randint(0, 23)
        submission_time = start_date + timedelta(days=days_offset, hours=hours_offset)
        
        # Random city
        city = random.choice(CITIES)
        city_multiplier = CITY_EFFICIENCY[city]
        
        # Generate document statuses and processing times
        documents = {}
        total_processing_time = 0
        has_missing_docs = False
        resubmission_count = 0
        
        for doc_type in DOCUMENT_TYPES:
            # 15% chance of missing document initially
            if random.random() < 0.15:
                status = 'missing'
                has_missing_docs = True
                processing_time = 0
                # Missing docs add delay (vendor needs to resubmit)
                resubmission_delay = random.randint(24, 120)  # 1-5 days
                total_processing_time += resubmission_delay
                resubmission_count += 1
            else:
                # 10% chance of rejection requiring resubmission
                if random.random() < 0.10:
                    status = 'rejected'
                    resubmission_count += 1
                    # Rejected docs take initial processing + resubmission time
                    base_time = np.random.normal(
                        BASE_PROCESSING_TIMES[doc_type]['mean'],
                        BASE_PROCESSING_TIMES[doc_type]['std']
                    )
                    resubmission_delay = random.randint(24, 96)
                    processing_time = max(1, base_time * city_multiplier + resubmission_delay)
                else:
                    # 5% chance still pending (bottleneck)
                    if random.random() < 0.05:
                        status = 'pending'
                        # Pending docs have extended processing times
                        base_time = np.random.normal(
                            BASE_PROCESSING_TIMES[doc_type]['mean'] * 2,
                            BASE_PROCESSING_TIMES[doc_type]['std']
                        )
                    else:
                        status = 'verified'
                        base_time = np.random.normal(
                            BASE_PROCESSING_TIMES[doc_type]['mean'],
                            BASE_PROCESSING_TIMES[doc_type]['std']
                        )
                    
                    processing_time = max(1, base_time * city_multiplier)
            
            documents[f'{doc_type}_status'] = status
            documents[f'{doc_type}_processing_hours'] = round(processing_time, 2)
            total_processing_time += processing_time
        
        # Determine overall approval status
        all_verified = all(documents[f'{dt}_status'] == 'verified' for dt in DOCUMENT_TYPES)
        any_rejected = any(documents[f'{dt}_status'] == 'rejected' for dt in DOCUMENT_TYPES)
        any_pending = any(documents[f'{dt}_status'] == 'pending' for dt in DOCUMENT_TYPES)
        
        if all_verified:
            approval_status = 'approved'
        elif any_rejected or has_missing_docs:
            approval_status = 'rejected'
        elif any_pending:
            approval_status = 'pending'
        else:
            approval_status = 'under_review'
        
        # Add some random administrative overhead
        admin_overhead = random.randint(2, 12)
        total_processing_time += admin_overhead
        
        # Calculate completion time
        completion_time = submission_time + timedelta(hours=total_processing_time)
        
        # Determine if this is a delayed application (>72 hours for approval)
        is_delayed = total_processing_time > 72
        
        # Peak hour inefficiency (applications submitted during peak hours take longer)
        submission_hour = submission_time.hour
        is_peak_hour = 9 <= submission_hour <= 17  # Business hours
        
        vendor_data = {
            'vendor_id': f'V{vendor_id:05d}',
            'submission_timestamp': submission_time,
            'city': city,
            'country': get_country(city),
            'submission_hour': submission_hour,
            'is_peak_hour': is_peak_hour,
            **documents,
            'resubmission_count': resubmission_count,
            'total_processing_hours': round(total_processing_time, 2),
            'approval_status': approval_status,
            'completion_timestamp': completion_time if approval_status in ['approved', 'rejected'] else None,
            'is_delayed': is_delayed,
            'admin_overhead_hours': admin_overhead
        }
        
        vendors.append(vendor_data)
    
    return pd.DataFrame(vendors)

def get_country(city):
    """Map city to country"""
    city_country_map = {
        'Dubai': 'UAE',
        'Abu Dhabi': 'UAE',
        'Riyadh': 'Saudi Arabia',
        'Jeddah': 'Saudi Arabia',
        'Cairo': 'Egypt',
        'Amman': 'Jordan',
        'Doha': 'Qatar',
        'Kuwait City': 'Kuwait'
    }
    return city_country_map.get(city, 'Unknown')

def add_derived_features(df):
    """Add derived features for analysis"""
    
    # Calculate processing days
    df['processing_days'] = df['total_processing_hours'] / 24
    
    # Identify bottleneck document (slowest processing)
    doc_processing_cols = [col for col in df.columns if col.endswith('_processing_hours')]
    df['bottleneck_document'] = df[doc_processing_cols].idxmax(axis=1).str.replace('_processing_hours', '')
    
    # Count missing/rejected documents
    df['missing_doc_count'] = sum(df[f'{dt}_status'] == 'missing' for dt in DOCUMENT_TYPES)
    df['rejected_doc_count'] = sum(df[f'{dt}_status'] == 'rejected' for dt in DOCUMENT_TYPES)
    
    # Efficiency score (0-100, higher is better)
    df['efficiency_score'] = 100 - (df['total_processing_hours'] / 200 * 100).clip(0, 100)
    
    # Day of week
    df['submission_day_of_week'] = pd.to_datetime(df['submission_timestamp']).dt.day_name()
    
    return df

def main():
    """Generate and save vendor approval dataset"""
    
    print("Generating synthetic vendor approval data...")
    df = generate_vendor_applications()
    
    print("Adding derived features...")
    df = add_derived_features(df)
    
    # Save to CSV
    output_file = 'vendor_approval_data.csv'
    df.to_csv(output_file, index=False)
    
    print(f"\n✅ Dataset generated successfully!")
    print(f"📊 Total vendors: {len(df)}")
    print(f"💾 Saved to: {output_file}")
    
    # Print summary statistics
    print("\n" + "="*60)
    print("DATASET SUMMARY")
    print("="*60)
    
    print(f"\nApproval Status Distribution:")
    print(df['approval_status'].value_counts())
    
    print(f"\nCity Distribution:")
    print(df['city'].value_counts())
    
    print(f"\nAverage Processing Time: {df['total_processing_hours'].mean():.2f} hours ({df['processing_days'].mean():.2f} days)")
    print(f"Delayed Applications (>72h): {df['is_delayed'].sum()} ({df['is_delayed'].sum()/len(df)*100:.1f}%)")
    print(f"Applications with Resubmissions: {(df['resubmission_count'] > 0).sum()} ({(df['resubmission_count'] > 0).sum()/len(df)*100:.1f}%)")
    
    print(f"\nBottleneck Documents:")
    print(df['bottleneck_document'].value_counts())
    
    print(f"\nAverage Processing Time by City:")
    city_stats = df.groupby('city')['total_processing_hours'].mean().sort_values(ascending=False)
    for city, hours in city_stats.items():
        print(f"  {city}: {hours:.2f} hours ({hours/24:.2f} days)")
    
    print("\n" + "="*60)

if __name__ == "__main__":
    main()
