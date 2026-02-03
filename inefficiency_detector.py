"""
Inefficiency Detection Engine for Vendor Approval Workflow
Identifies bottlenecks, patterns, and inefficiencies in the approval process
"""

import pandas as pd
import numpy as np
from collections import defaultdict

class InefficiencyDetector:
    """Detects and analyzes inefficiencies in vendor approval workflow"""
    
    def __init__(self, df):
        """Initialize with vendor approval dataframe"""
        self.df = df.copy()
        self.inefficiencies = []
        self.recommendations = []
    
    def detect_all_inefficiencies(self):
        """Run all inefficiency detection methods"""
        
        self.detect_document_bottlenecks()
        self.detect_regional_disparities()
        self.detect_resubmission_patterns()
        self.detect_time_based_patterns()
        self.detect_outliers()
        
        return {
            'inefficiencies': self.inefficiencies,
            'recommendations': self.recommendations
        }
    
    def detect_document_bottlenecks(self):
        """Identify which document types cause the most delays"""
        
        doc_types = ['drivers_license', 'vehicle_registration', 'insurance', 'background_check']
        doc_stats = {}
        
        for doc_type in doc_types:
            processing_col = f'{doc_type}_processing_hours'
            status_col = f'{doc_type}_status'
            
            avg_time = self.df[processing_col].mean()
            rejection_rate = (self.df[status_col] == 'rejected').sum() / len(self.df) * 100
            missing_rate = (self.df[status_col] == 'missing').sum() / len(self.df) * 100
            pending_rate = (self.df[status_col] == 'pending').sum() / len(self.df) * 100
            
            doc_stats[doc_type] = {
                'avg_processing_hours': avg_time,
                'rejection_rate': rejection_rate,
                'missing_rate': missing_rate,
                'pending_rate': pending_rate
            }
        
        # Find the biggest bottleneck
        bottleneck = max(doc_stats.items(), key=lambda x: x[1]['avg_processing_hours'])
        
        self.inefficiencies.append({
            'type': 'Document Bottleneck',
            'severity': 'High' if bottleneck[1]['avg_processing_hours'] > 40 else 'Medium',
            'description': f"{bottleneck[0].replace('_', ' ').title()} has the longest average processing time ({bottleneck[1]['avg_processing_hours']:.1f} hours)",
            'impact': f"{bottleneck[1]['rejection_rate']:.1f}% rejection rate, {bottleneck[1]['pending_rate']:.1f}% pending rate"
        })
        
        self.recommendations.append({
            'category': 'Document Processing',
            'priority': 'High',
            'recommendation': f"Allocate more resources to {bottleneck[0].replace('_', ' ')} verification to reduce the {bottleneck[1]['avg_processing_hours']:.1f}-hour average processing time",
            'expected_impact': 'Could reduce overall approval time by 20-30%'
        })
        
        return doc_stats
    
    def detect_regional_disparities(self):
        """Identify cities/regions with significantly slower processing"""
        
        regional_stats = self.df.groupby('city').agg({
            'total_processing_hours': ['mean', 'median', 'std'],
            'is_delayed': 'mean',
            'resubmission_count': 'mean'
        }).round(2)
        
        regional_stats.columns = ['_'.join(col).strip() for col in regional_stats.columns.values]
        regional_stats = regional_stats.sort_values('total_processing_hours_mean', ascending=False)
        
        # Find slowest and fastest cities
        slowest_city = regional_stats.index[0]
        fastest_city = regional_stats.index[-1]
        
        slowest_time = regional_stats.iloc[0]['total_processing_hours_mean']
        fastest_time = regional_stats.iloc[-1]['total_processing_hours_mean']
        
        time_difference = slowest_time - fastest_time
        
        self.inefficiencies.append({
            'type': 'Regional Disparity',
            'severity': 'High' if time_difference > 40 else 'Medium',
            'description': f"{slowest_city} takes {time_difference:.1f} hours longer than {fastest_city} on average",
            'impact': f"{slowest_city}: {slowest_time:.1f}h avg vs {fastest_city}: {fastest_time:.1f}h avg"
        })
        
        self.recommendations.append({
            'category': 'Regional Operations',
            'priority': 'High',
            'recommendation': f"Investigate and replicate {fastest_city}'s processes in {slowest_city}. Consider adding staff or streamlining verification in slower regions.",
            'expected_impact': f'Could save {time_difference:.1f} hours per application in {slowest_city}'
        })
        
        return regional_stats
    
    def detect_resubmission_patterns(self):
        """Analyze patterns in document resubmissions"""
        
        resubmission_rate = (self.df['resubmission_count'] > 0).sum() / len(self.df) * 100
        avg_resubmissions = self.df[self.df['resubmission_count'] > 0]['resubmission_count'].mean()
        
        # Impact of resubmissions on processing time
        with_resubmissions = self.df[self.df['resubmission_count'] > 0]['total_processing_hours'].mean()
        without_resubmissions = self.df[self.df['resubmission_count'] == 0]['total_processing_hours'].mean()
        
        time_penalty = with_resubmissions - without_resubmissions
        
        if resubmission_rate > 50:
            self.inefficiencies.append({
                'type': 'High Resubmission Rate',
                'severity': 'Critical',
                'description': f"{resubmission_rate:.1f}% of applications require resubmissions",
                'impact': f"Adds average of {time_penalty:.1f} hours to processing time"
            })
            
            self.recommendations.append({
                'category': 'Application Quality',
                'priority': 'Critical',
                'recommendation': "Implement upfront document validation and provide clear guidelines to vendors before submission to reduce resubmission rate",
                'expected_impact': f'Could reduce processing time by {time_penalty:.1f} hours per application'
            })
        
        return {
            'resubmission_rate': resubmission_rate,
            'avg_resubmissions': avg_resubmissions,
            'time_penalty': time_penalty
        }
    
    def detect_time_based_patterns(self):
        """Detect patterns based on submission time"""
        
        # Peak hour analysis
        peak_hour_avg = self.df[self.df['is_peak_hour'] == True]['total_processing_hours'].mean()
        off_peak_avg = self.df[self.df['is_peak_hour'] == False]['total_processing_hours'].mean()
        
        peak_difference = peak_hour_avg - off_peak_avg
        
        if abs(peak_difference) > 10:
            severity = 'High' if abs(peak_difference) > 20 else 'Medium'
            
            if peak_difference > 0:
                self.inefficiencies.append({
                    'type': 'Peak Hour Bottleneck',
                    'severity': severity,
                    'description': f"Applications submitted during business hours (9-5) take {peak_difference:.1f} hours longer",
                    'impact': f"Peak: {peak_hour_avg:.1f}h vs Off-peak: {off_peak_avg:.1f}h"
                })
                
                self.recommendations.append({
                    'category': 'Resource Allocation',
                    'priority': 'Medium',
                    'recommendation': "Increase staffing during peak submission hours or implement queue management to balance workload",
                    'expected_impact': f'Could reduce peak-hour processing by {peak_difference:.1f} hours'
                })
        
        # Day of week analysis
        dow_stats = self.df.groupby('submission_day_of_week')['total_processing_hours'].mean().sort_values(ascending=False)
        
        return {
            'peak_hour_avg': peak_hour_avg,
            'off_peak_avg': off_peak_avg,
            'peak_difference': peak_difference,
            'day_of_week_stats': dow_stats
        }
    
    def detect_outliers(self):
        """Identify outlier applications with unusually long processing times"""
        
        # Calculate outliers using IQR method
        Q1 = self.df['total_processing_hours'].quantile(0.25)
        Q3 = self.df['total_processing_hours'].quantile(0.75)
        IQR = Q3 - Q1
        
        outlier_threshold = Q3 + 1.5 * IQR
        outliers = self.df[self.df['total_processing_hours'] > outlier_threshold]
        
        outlier_rate = len(outliers) / len(self.df) * 100
        
        if outlier_rate > 5:
            self.inefficiencies.append({
                'type': 'Processing Time Outliers',
                'severity': 'Medium',
                'description': f"{outlier_rate:.1f}% of applications have unusually long processing times (>{outlier_threshold:.1f}h)",
                'impact': f"{len(outliers)} applications affected"
            })
            
            # Analyze common characteristics of outliers
            outlier_cities = outliers['city'].value_counts().head(3)
            
            self.recommendations.append({
                'category': 'Process Optimization',
                'priority': 'Medium',
                'recommendation': f"Investigate outlier cases, particularly in {outlier_cities.index[0]}. Implement automated alerts for applications exceeding {outlier_threshold:.0f} hours.",
                'expected_impact': 'Reduce extreme delays and improve vendor satisfaction'
            })
        
        return {
            'outlier_count': len(outliers),
            'outlier_rate': outlier_rate,
            'outlier_threshold': outlier_threshold
        }
    
    def get_summary_report(self):
        """Generate a summary report of all inefficiencies"""
        
        report = {
            'total_inefficiencies': len(self.inefficiencies),
            'critical_count': sum(1 for i in self.inefficiencies if i['severity'] == 'Critical'),
            'high_count': sum(1 for i in self.inefficiencies if i['severity'] == 'High'),
            'medium_count': sum(1 for i in self.inefficiencies if i['severity'] == 'Medium'),
            'inefficiencies': self.inefficiencies,
            'recommendations': sorted(self.recommendations, 
                                     key=lambda x: {'Critical': 0, 'High': 1, 'Medium': 2, 'Low': 3}[x['priority']])
        }
        
        return report

def analyze_inefficiencies(df):
    """Main function to analyze inefficiencies"""
    
    detector = InefficiencyDetector(df)
    detector.detect_all_inefficiencies()
    
    return detector.get_summary_report()

if __name__ == "__main__":
    # Test the inefficiency detector
    df = pd.read_csv('vendor_approval_data.csv')
    
    print("="*60)
    print("INEFFICIENCY DETECTION REPORT")
    print("="*60)
    
    report = analyze_inefficiencies(df)
    
    print(f"\n📊 Total Inefficiencies Detected: {report['total_inefficiencies']}")
    print(f"   - Critical: {report['critical_count']}")
    print(f"   - High: {report['high_count']}")
    print(f"   - Medium: {report['medium_count']}")
    
    print("\n" + "="*60)
    print("DETECTED INEFFICIENCIES")
    print("="*60)
    
    for i, ineff in enumerate(report['inefficiencies'], 1):
        print(f"\n{i}. [{ineff['severity']}] {ineff['type']}")
        print(f"   Description: {ineff['description']}")
        print(f"   Impact: {ineff['impact']}")
    
    print("\n" + "="*60)
    print("RECOMMENDATIONS")
    print("="*60)
    
    for i, rec in enumerate(report['recommendations'], 1):
        print(f"\n{i}. [{rec['priority']}] {rec['category']}")
        print(f"   Action: {rec['recommendation']}")
        print(f"   Expected Impact: {rec['expected_impact']}")
    
    print("\n" + "="*60)
